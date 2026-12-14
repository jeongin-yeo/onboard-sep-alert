"""Calendar blocks, fold assignment and fold-boundary exclusion for the grouped cross-validation of the TCN.

folds.py -- 교차검증의 달력 block 과 fold 경계 제외.

block: 위성과 무관한 달력 구간. 이벤트(손라벨 ∪ NOAA 카탈로그)를 ±PAD_DAYS 넓혀 겹치면 합친 것이
  event block 이고, 그 사이 조용한 기간은 QUIET_BLOCK_DAYS(21일 =
  event block 폭) 단위 quiet block 으로 나눈다. 표적(라벨)은 손라벨만 쓴다(dataset.py).
  개발 구간의 모든 tick 이 block 하나에 속한다. block 은 (start, end] 이고 tick 은 start < t_end ≤ end 이면 속한다.
fold: K = 5, sklearn StratifiedGroupKFold(그룹 = block, 층 = window 표적). 같은 달력 block 이므로
  한 이벤트를 본 모든 위성의 window 가 같은 fold 에 들고, fold 마다 양성 window 비율이 고르다. 층을 쓰지 않는 방식
  (GroupKFold, 개발 구간 15분 tick 수 균형)은 비교 보고용으로만 둔다(assign_folds_groupkfold).
경계 제외: fold 경계 양쪽에서 window_len tick 만큼 학습 window 를 뺀다. 학습 window 와 검증 window 가 입력 tick 을
  공유하지 않게 하기 위한 값이다(튜닝값 아님). 배경은 과거만 쓰고 라벨을 담지 않으므로 넣지 않는다.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

DAY_MS = 86_400_000
PAD_DAYS = 10            # 이벤트 ±10일 [day]
QUIET_BLOCK_DAYS = 21    # event block 폭(이벤트 ±10일)과 같음 [day]
K = 5                    # fold 수


def merge_intervals(iv) -> list:
    """[(a, b)] 를 겹치거나 닿으면 합친다."""
    out = []
    for a, b in sorted((int(a), int(b)) for a, b in iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def independent_events(event_iv) -> list:
    """여러 위성의 이벤트(onset_ms, end_ms)를 달력에서 겹치면 같은 이벤트로 본 목록(fold 별 독립 이벤트 수 보고용)."""
    return merge_intervals(event_iv)


def calendar_blocks(event_iv, start_ms: int, end_ms: int, bin_ms: int,
                    pad_days: float = PAD_DAYS, quiet_days: float = QUIET_BLOCK_DAYS) -> pd.DataFrame:
    """block 표: block_id, start_ms, end_ms, kind(event/quiet), n_events(독립 이벤트 수). 경계는 bin 격자에 맞춘다."""
    pad = int(pad_days * DAY_MS)
    snap = lambda t: int(np.clip((int(t) // bin_ms) * bin_ms, start_ms, end_ms))
    ev = independent_events(event_iv)
    padded = merge_intervals([(snap(a - pad), snap(b + pad)) for a, b in ev])
    padded = [(a, b) for a, b in padded if b > a]
    rows, cur = [], start_ms
    for a, b in padded + [(end_ms, end_ms)]:
        if a > cur:                                            # 조용한 기간을 거의 같은 길이로 나눈다
            n = max(1, int(round((a - cur) / (quiet_days * DAY_MS))))
            cuts = [cur + int(round((a - cur) * i / n / bin_ms)) * bin_ms for i in range(n)] + [a]
            rows += [(c0, c1, "quiet") for c0, c1 in zip(cuts[:-1], cuts[1:]) if c1 > c0]
        if b > a:
            rows.append((a, b, "event"))
        cur = max(cur, b)
    df = pd.DataFrame(rows, columns=["start_ms", "end_ms", "kind"])
    df["n_events"] = [sum(1 for e0, e1 in ev if e0 < r.end_ms and e1 > r.start_ms) for r in df.itertuples()]
    df.insert(0, "block_id", np.arange(len(df)))
    return df


def block_of(t_end_ms, blocks: pd.DataFrame) -> np.ndarray:
    """tick(bin 종료 시각) → block_id. 어느 block 에도 없으면 -1."""
    t = np.asarray(t_end_ms, dtype=np.int64)
    i = np.searchsorted(blocks["end_ms"].to_numpy(dtype=np.int64), t, side="left")
    ok = (i < len(blocks))
    ok[ok] &= t[ok] > blocks["start_ms"].to_numpy(dtype=np.int64)[i[ok]]
    return np.where(ok, i, -1)


def assign_folds(blocks: pd.DataFrame, window_block: np.ndarray, window_y: np.ndarray, k: int = K) -> pd.DataFrame:
    """StratifiedGroupKFold(그룹 = block, 층 = window 표적)로 block 마다 fold 를 정한다. window 가 없는 block 은 -1."""
    fold = np.full(len(blocks), -1)
    sgk = StratifiedGroupKFold(n_splits=k)
    for f, (_, val) in enumerate(sgk.split(np.zeros(len(window_y)), np.asarray(window_y), groups=np.asarray(window_block))):
        fold[np.unique(np.asarray(window_block)[val])] = f
    out = blocks.copy()
    out["fold"] = fold
    return out


def assign_folds_by_size(blocks: pd.DataFrame, block_size, k: int = K) -> pd.DataFrame:
    """다른 검출기 손라벨 전이용: 사건 크기가 fold 마다 골고루, 가장 큰 것과 가장 작은 것도 고르게 나눈다. event block 을 크기
    (block_size: 그 block 사건 세기의 최대, 없으면 nan) 큰 순으로 뱀 순서(0…k−1, k−1…0, …)로 나누고, quiet block 은 시간순으로
    그때까지 날 수가 가장 적은 fold 에 넣는다. block 단위·경계 제외(boundary_excluded)는 assign_folds 와 같다."""
    size = np.asarray(block_size, dtype=float)
    dur = ((blocks["end_ms"] - blocks["start_ms"]) / DAY_MS).to_numpy(dtype=float)
    fold = np.full(len(blocks), -1)
    ev = np.flatnonzero((blocks["kind"] == "event").to_numpy())
    ev = ev[np.argsort(-np.nan_to_num(size[ev], nan=-np.inf), kind="stable")]
    snake = [f for r in range(len(ev) // k + 1) for f in (range(k) if r % 2 == 0 else range(k - 1, -1, -1))]
    fold[ev] = snake[:len(ev)]
    days = np.array([dur[ev][fold[ev] == f].sum() for f in range(k)])
    for i in np.flatnonzero((blocks["kind"] != "event").to_numpy()):
        f = int(np.argmin(days))
        fold[i] = f
        days[f] += dur[i]
    out = blocks.copy()
    out["fold"] = fold
    return out


def assign_folds_groupkfold(blocks: pd.DataFrame, bin_ms: int, k: int = K) -> pd.DataFrame:
    """층을 쓰지 않는 방식(비교 보고용): GroupKFold(group = block, 표본 = 개발 구간의 15분 tick)."""
    n_ticks = ((blocks["end_ms"] - blocks["start_ms"]) // bin_ms).to_numpy()
    groups = np.repeat(blocks["block_id"].to_numpy(), n_ticks)
    fold = np.full(len(blocks), -1)
    for f, (_, val) in enumerate(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups)):
        fold[np.unique(groups[val])] = f
    out = blocks.copy()
    out["fold"] = fold
    return out


def boundary_excluded(t_end_ms, blocks: pd.DataFrame, val_fold: int, window_len: int, bin_ms: int) -> np.ndarray:
    """val_fold 를 검증으로 둘 때 학습에서 뺄 tick(True). 검증 block 이 학습 block 과 닿는 경계마다
    경계 앞 window_len tick(검증 block 시작 전)과 경계 뒤 window_len tick(검증 block 끝 뒤)을 뺀다."""
    t = np.asarray(t_end_ms, dtype=np.int64)
    w = window_len * bin_ms
    drop = np.zeros(len(t), dtype=bool)
    b = blocks.sort_values("start_ms").reset_index(drop=True)
    for i, r in b.iterrows():
        if r["fold"] != val_fold:
            continue
        if i > 0 and b.at[i - 1, "fold"] != val_fold:
            drop |= (t > r["start_ms"] - w) & (t <= r["start_ms"])
        if i < len(b) - 1 and b.at[i + 1, "fold"] != val_fold:
            drop |= (t > r["end_ms"]) & (t <= r["end_ms"] + w)
    return drop


def fold_summary(blocks: pd.DataFrame, event_iv, window_block=None, window_y=None) -> pd.DataFrame:
    """fold 별 block 수, 기간[day], 독립 이벤트 수(event_iv, 손라벨), window 가 주어지면 window 수·양성 수·양성 비율."""
    ev = independent_events(event_iv)
    fold_of_block = blocks.set_index("block_id")["fold"]
    wf = fold_of_block.reindex(np.asarray(window_block)).to_numpy() if window_block is not None else None
    rows = []
    for f, g in blocks.groupby("fold"):
        n_ev = sum(1 for e0, e1 in ev if any((e0 < r.end_ms) and (e1 > r.start_ms) for r in g.itertuples()))
        r = {"fold": int(f), "n_blocks": len(g), "n_event_blocks": int((g["kind"] == "event").sum()),
             "days": float((g["end_ms"] - g["start_ms"]).sum() / DAY_MS), "n_independent_events": n_ev}
        if wf is not None:
            m = wf == f
            r.update({"n_windows": int(m.sum()), "n_positive": int(np.asarray(window_y)[m].sum()),
                      "positive_frac": float(np.asarray(window_y)[m].mean()) if m.any() else np.nan})
        rows.append(r)
    return pd.DataFrame(rows)
