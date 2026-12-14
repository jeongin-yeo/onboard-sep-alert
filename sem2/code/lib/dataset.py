"""Build TCN training data: per-tick z inputs produced by the onboard core, complete windows, and binary nowcast targets from the committed hand labels.

입력 z 는 판정 코어를 그대로 돌려 만든다: Detector 가 매 tick 부르는 update(tick) 으로 분류기 입력 버퍼와 같은 z 를
기록한다(onboard_detector.classifier.zscore). 그래서 학습 입력과 추론 입력이 같은 경로에서 나온다.
window: 15분 격자에서 연속 window_len tick. 결측 tick(z = nan)이 하나라도 든 window 는 쓰지 않는다.
  코어도 그런 window 로는 추론하지 않는다(분류기 출력 없음). 배열 모양은 (채널 수, window_len), 오래된 tick → 현재 tick.
표적: 이진 nowcast. window 마지막 tick 이 손라벨 onset~end 안이면 1. 라벨 시각은 채점기와 같은
  bin 규칙으로 tick 에 대응시킨다(match.hand_label_refs: 원래 시각이 든 bin 의 종료 시각). onset_bin ≤ t_end ≤ end_bin.
손라벨은 커밋된 파일만 읽는다: 지정한 git 커밋(기본 HEAD)의 labels/ 파일을 git show 로 읽고 작업 트리의
수정본은 쓰지 않는다. manifest 에는 label_record 의 커밋 hash 와 파일별 sha256(LF 기준)을 남긴다.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import match
import poes_io
from onboard_detector import classifier as clm
from onboard_detector.actionpoint import APConfig
from onboard_detector.step import ChannelParams, Detector

LABEL_DIR = (_EW / "sem2/data/labels")
LABEL_CHANNEL = "omni_p6"                      # 라벨링 채널
LABEL_COMMIT = "HEAD"                          # 커밋된 라벨만 읽는다
INCLUDE_UNSURE = True                          # unsure 이벤트도 표적에 넣음
TEST_SAT = "metop03"
TEST_LABEL_DIR = LABEL_DIR / "v2"              # 시험 라벨은 labels/v2(고정 커밋은 sweep_full.TEST_LABEL)


class _ZRecorder:
    """Detector.classifier 자리에 넣어 매 tick z 만 기록한다(추론은 하지 않음)."""

    def __init__(self, channels, z_eps, z_clip):
        self.channels, self.z_eps, self.z_clip = list(channels), z_eps, z_clip
        self.t, self.z = [], []

    def update(self, tick) -> None:
        self.t.append(tick.t_end_ms)
        self.z.append([clm.zscore(tick.channels[c].value, tick.channels[c].m, tick.channels[c].s, self.z_eps, self.z_clip)
                       for c in self.channels])

    def __call__(self, tick):
        return None


def tick_z(t_end_ms, means: dict, params: dict, bin_ms: int, nominal: int,
           z_eps: float = clm.Z_EPS, z_clip: float = clm.Z_CLIP) -> pd.DataFrame:
    """bin 값(채널별 #/s 배열)을 코어에 넣어 tick 별 z [무차원] 표를 만든다. 열: t_end_ms, z_<채널>.
    z_eps·z_clip 기본값은 코어와 같다. 다른 값은 진단용."""
    rec = _ZRecorder(params, z_eps, z_clip)
    det = Detector(params, APConfig("always_on_classifier", 1, 1), bin_ms, nominal, classifier=rec)
    chs = list(params)
    cols = [np.asarray(means[c], dtype=np.float64).tolist() for c in chs]
    for i, t in enumerate(np.asarray(t_end_ms, dtype=np.int64).tolist()):
        det.step_tick(t, {c: cols[j][i] for j, c in enumerate(chs)})
    z = np.asarray(rec.z, dtype=np.float64).reshape(len(rec.t), len(chs))
    return pd.DataFrame({"t_end_ms": np.asarray(rec.t, dtype=np.int64), **{f"z_{c}": z[:, j] for j, c in enumerate(chs)}})


def sat_tick_z(sat: str, params: dict, start_ms: int, end_ms: int, tables: dict) -> pd.DataFrame:
    """위성 1기의 개발 구간(start < t_end ≤ end) tick z. 집계 캐시 = 코어 집계 함수 출력."""
    bin_ms, nominal = poes_io.aggregation_params(tables)
    aggs = {c: poes_io.load_agg(sat, c, tables) for c in params}
    t = next(iter(aggs.values())).index.asi8 // 10**6
    sel = (t > start_ms) & (t <= end_ms)
    return tick_z(t[sel], {c: aggs[c]["mean"].to_numpy()[sel] for c in params}, params, bin_ms, nominal)


def z_matrix(df: pd.DataFrame, channels: list) -> np.ndarray:
    return df[[f"z_{c}" for c in channels]].to_numpy(dtype=np.float64)


def window_ends(z: np.ndarray, window_len: int = clm.WINDOW_LEN) -> np.ndarray:
    """완전한 window(nan 없음)의 마지막 tick 인덱스. z: (tick 수, 채널 수), tick 은 15분 격자로 연속이어야 한다."""
    if len(z) < window_len:
        return np.zeros(0, dtype=np.int64)
    ok = np.isfinite(z).all(axis=1).astype(np.int64)
    run = np.convolve(ok, np.ones(window_len, dtype=np.int64), mode="valid")
    return np.flatnonzero(run == window_len) + window_len - 1


def windows(z: np.ndarray, ends: np.ndarray, window_len: int = clm.WINDOW_LEN) -> np.ndarray:
    """(window 수, 채널 수, window_len) float32. ClassifierWrapper.window() 와 같은 배치(오래된 tick → 현재)."""
    v = np.lib.stride_tricks.sliding_window_view(z, window_len, axis=0)       # (tick 수 − L + 1, 채널 수, L)
    return np.ascontiguousarray(v[np.asarray(ends) - window_len + 1], dtype=np.float32)


def check_grid(t_end_ms: np.ndarray, bin_ms: int) -> None:
    if len(t_end_ms) > 1 and not (np.diff(t_end_ms) == bin_ms).all():
        raise ValueError("tick 이 15분 격자로 연속이 아니다(결측 bin 도 행으로 있어야 window 가 맞다)")


def label_path(sat: str, channel: str = LABEL_CHANNEL, label_dir: Path = LABEL_DIR) -> Path:
    if sat == TEST_SAT and Path(label_dir) == LABEL_DIR:       # 시험 위성은 TEST_LABEL_DIR(기본 labels/v2)
        label_dir = TEST_LABEL_DIR
    return Path(label_dir) / f"hand_labels_{sat}_{channel}.csv"


def _repo_rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(poes_io.REPO.resolve()).as_posix()
    except ValueError:
        raise ValueError(f"저장소 밖 라벨 경로: {path}(커밋된 라벨만 읽는다)") from None


LEGACY_LABEL_PREFIX = ("sem2/data/labels/", "sem2/labels/")   # 지금 경로, 고정 커밋 안의 이전 경로


def read_committed(path: Path, commit: str = LABEL_COMMIT) -> bytes | None:
    """커밋 안의 파일 내용(그 커밋에 없으면 None). 고정 커밋에는 라벨이 이전 경로(sem2/labels/)에 있으므로 거기서도 찾는다."""
    rel = _repo_rel(path)
    tries = [rel]
    if rel.startswith(LEGACY_LABEL_PREFIX[0]):
        tries.append(LEGACY_LABEL_PREFIX[1] + rel[len(LEGACY_LABEL_PREFIX[0]):])
    for r_ in tries:
        r = subprocess.run(["git", "-C", str(poes_io.REPO), "show", f"{commit}:{r_}"], capture_output=True)
        if r.returncode == 0:
            return r.stdout
    return _frozen_worktree(path, commit)


FROZEN_LABELS = LABEL_DIR / "FROZEN_SHA256.csv"


def _frozen_worktree(path: Path, commit: str) -> bytes | None:
    """git 기록에 그 커밋이 없을 때(공개 저장소 등) 작업 트리 파일을 읽되, data/labels/FROZEN_SHA256.csv 의
    (커밋, sem2 기준 경로) 의 sha256(LF 기준)과 같을 때만 쓴다. 표에 없으면 None, 내용이 다르면 멈춘다."""
    import csv as _csv
    import hashlib
    if not FROZEN_LABELS.exists():
        return None
    acta = LABEL_DIR.parents[1]
    try:
        rel = Path(path).resolve().relative_to(acta.resolve()).as_posix()
    except ValueError:
        return None
    rows = [r for r in _csv.reader(l for l in FROZEN_LABELS.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#"))]
    want = {(c, p): h for c, p, h in rows[1:]}
    full = subprocess.run(["git", "-C", str(poes_io.REPO), "rev-parse", "--verify", "-q", commit], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
    key = next(((c, p) for (c, p) in want if p == rel and (c == commit or c == full or c.startswith(commit))), None)
    if key is None or not Path(path).exists():
        return None
    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if got != want[key]:
        raise ValueError(f"{rel}: 고정 라벨({key[0][:8]})과 내용이 다름(sha256 {got[:12]} ≠ {want[key][:12]})")
    return raw


def load_hand_labels(sat: str, channel: str = LABEL_CHANNEL, label_dir: Path = LABEL_DIR,
                     commit: str | None = LABEL_COMMIT) -> pd.DataFrame | None:
    """커밋(기본 HEAD)의 손라벨. commit=None 은 저장소 밖 시험 자료용(작업 트리 파일을 그대로 읽음)."""
    p = label_path(sat, channel, label_dir)
    if commit is None:
        raw = p.read_bytes() if p.exists() else None
    else:
        raw = read_committed(p, commit)
        if raw is None and sat == TEST_SAT:                    # 시험 라벨이 그 커밋에 없으면 조용히 넘어가지 않음
            raise FileNotFoundError(f"{_repo_rel(p)} 이 커밋 {commit} 에 없음(v1 은 TEST_LABEL_DIR = LABEL_DIR, 커밋 2b3e828b)")
    return None if raw is None else pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)


def label_record(sats, commit: str = LABEL_COMMIT, channel: str = LABEL_CHANNEL, label_dir: Path = LABEL_DIR) -> dict:
    """manifest 용: 읽은 커밋 hash, 위성별 라벨 파일 경로·sha256(커밋된 내용, LF 기준), 작업 트리와 다른지(참고)."""
    import hashlib
    rev = subprocess.run(["git", "-C", str(poes_io.REPO), "rev-parse", commit], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
    rev = rev if rev and "\n" not in rev else commit             # 커밋이 없는 저장소에서는 요청한 해시를 그대로(내용은 FROZEN_SHA256 로 확인)
    files = {}
    for s in sats:
        p = label_path(s, channel, label_dir)
        raw = read_committed(p, commit)
        if raw is None:
            continue
        wt = p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else None
        files[s] = {"path": _repo_rel(p), "sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
                    "worktree_differs": wt != raw.replace(b"\r\n", b"\n")}
    return {"commit": rev, "requested": commit, "files": files}


def event_refs(labels: pd.DataFrame, bin_ms: int, include_unsure: bool = INCLUDE_UNSURE) -> pd.DataFrame:
    """손라벨 -> onset_ms·end_ms(bin 종료 시각). end 가 없는 행은 표적을 정할 수 없어 멈춘다."""
    refs = match.hand_label_refs(labels, bin_ms)
    if not np.isfinite(refs["end_ms"]).all():
        raise ValueError(f"end 가 없는 손라벨: event_id {refs.loc[~np.isfinite(refs['end_ms']), 'ref_id'].tolist()}")
    if not include_unsure:
        refs = refs[~refs["unsure"]]
    return refs.reset_index(drop=True)


def nowcast_target(t_end_ms: np.ndarray, refs: pd.DataFrame) -> np.ndarray:
    """이진 nowcast 표적(int8): onset_bin ≤ t_end ≤ end_bin 이면 1."""
    t = np.asarray(t_end_ms, dtype=np.int64)
    y = np.zeros(len(t), dtype=np.int8)
    for a, b in zip(refs["onset_ms"].astype(np.int64), refs["end_ms"].astype(np.int64)):
        y[(t >= a) & (t <= b)] = 1
    return y


def channel_params(watchpoint_table: dict, channels: list, bin_ms: int) -> dict:
    """watchpoint table(params/ 또는 소스 표)의 W·k 와 1계수 해상도 floor 로 ChannelParams. z 에는 W 만 쓰인다."""
    dt = watchpoint_table["sample_interval_s"]["value"]
    out = {}
    for c in channels:
        e = watchpoint_table["watchpoints"][c]
        ratio = poes_io.sample_ratio(c, {"watchpoint": watchpoint_table})
        floor = poes_io.quantum_spec(c) * dt * ratio / (bin_ms / 1000)
        out[c] = ChannelParams(e["bg_window_days"]["value"], e["k"]["value"], floor, ratio)
    return out
