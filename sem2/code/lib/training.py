"""Shared training helpers: windows and folds, out-of-fold (OOF) probabilities, deploy-epoch rule, and the gated / always-on operating-point search.
training.py -- TCN 1차 시나리오의 소스 안 학습·OOF·gated 선택.

자료: 소스(위성 묶음)마다, AI 입력 조합(C1/C3/C5)마다 위성별 tick 표(dataset.py: t_end_ms, z, 표적 y)와 달력 block
  (folds.py). window 는 결측 없는 것만 쓴다. fold 는 window 표적으로 층화한 StratifiedGroupKFold(그룹 = block)로 정한다.
OOF: fold f 의 tick 확률은 fold f 를 학습하지 않은 모델로 낸다. 학습 window = 다른 fold − 경계 제외, 조기종료 검증 =
  fold f(held-out fold 그대로, 추가 분할 없음). 확률은 window 하나씩 계산한다(tcn.predict_proba).
  조기종료와 τ·M·gate_n 선택이 모두 OOF fold 를 쓰므로 소스 안 성능은 약간 낙관적이다("소스 교차검증 성능(선택에 사용)").
배포 모델: 개발 구간 전체로 epoch = fold 조기종료 지점(best epoch) 평균만큼 한 번 더 학습한 단일 모델. 시드마다 하나.
gated 선택: 저장한 OOF 확률을 StoredClassifier 로 코어 상태기계에 넣어 gate_n·M·τ 를 함께 탐색한다. 게이트는
  omni_p6 단일 채널 규칙(C1), watchpoint(W·k)는 규칙 선택의 기준선 고정. always-on AI 는 M·τ. 배경·임계·판정(WP)은 AP 값과
  무관하므로 위성마다 한 번만 코어로 돌리고, 조합마다 코어의 actionpoint 만 다시 돌린다(step.rerun_ap).
선택 규칙: F1(손라벨) 최고 → FP/유효 관측일 낮음 → gate_n 작음 → M 작음 → τ 높음.
게이트 닫힘 방식(gate_close): rule·classifier(래치) 두 방식을 모두 탐색하고 합친 후보에 같은 선택 규칙을 쓴다.
  모든 키가 같은 완전 동률이면 rule 을 먼저 둔다(성능이 같으면 AI 호출이 적은 쪽).
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import dataclasses
import itertools

import numpy as np
import pandas as pd

import dataset as dsm
import folds as fdm
import match
import tcn
from onboard_detector import classifier as clm
from onboard_detector import step as stm
from onboard_detector.actionpoint import APConfig

GATE_CHANNELS = ["omni_p6"]                     # 게이트 = omni_p6 단일 채널 규칙(C1)
GATE_N_GRID = [1, 2, 3, 4, 5, 6]                # 게이트 지속 tick 수 격자 [tick]
GATE_CLOSE_GRID = ["rule", "classifier"]        # 게이트 닫힘 방식: 두 방식을 함께 탐색
M_GRID = [1, 2, 3, 4, 5, 6]                     # 분류기 지속 tick 수 격자(N 과 같은 범위) [tick]
TAU_MIN = 0.5                                   # τ 격자는 0.5 이상(곡선·표도 0.5 이상만)
TAU_GRID = sorted({float(round(t, 3)) for t in np.arange(TAU_MIN, 0.951, 0.05)}
                  | {0.85, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999})   # 0.05 간격 + 0.9 위쪽 조밀 구간
SELECT_ORDER = ["f1", "fp_per_obs_day", "gate_n", "alert_m", "tau", "gate_close_rank"]
SELECT_ASC = [False, True, True, True, False, True]  # τ 는 높은 쪽 우선. 완전 동률이면 rule 먼저
REFERENCE_SET = "hand_labels"


# ── 자료 ─────────────────────────────────────────────────────
def attach_blocks(df: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    bid = fdm.block_of(out["t_end_ms"].to_numpy(), blocks)
    if (bid < 0).any():
        raise ValueError("block 밖 tick 이 있다(개발 구간과 block 범위가 다름)")
    out["block_id"] = bid
    return out


def assign_window_folds(blocks: pd.DataFrame, meta: pd.DataFrame, y) -> tuple[pd.DataFrame, pd.DataFrame]:
    """window 표적으로 층화한 StratifiedGroupKFold 로 block fold 를 정하고 window 메타에 fold 를 붙인다."""
    b = fdm.assign_folds(blocks, meta["block_id"].to_numpy(), np.asarray(y))
    m = meta.copy()
    m["fold"] = b["fold"].to_numpy()[m["block_id"].to_numpy()]
    return b, m


def source_windows(ticks: dict, channels: list, window_len: int = clm.WINDOW_LEN):
    """위성별 tick 표 → (X, y, 메타 DataFrame[sat, t_end_ms, block_id]). 결측 없는 window 만."""
    xs, ys, metas = [], [], []
    for sat, df in ticks.items():
        z = dsm.z_matrix(df, channels)
        ends = dsm.window_ends(z, window_len)
        xs.append(dsm.windows(z, ends, window_len))
        ys.append(df["y"].to_numpy()[ends])
        metas.append(pd.DataFrame({"sat": sat, "t_end_ms": df["t_end_ms"].to_numpy()[ends],
                                   "block_id": df["block_id"].to_numpy()[ends]}))
    return np.concatenate(xs), np.concatenate(ys), pd.concat(metas, ignore_index=True)


# ── OOF 와 배포 모델 ──────────────────────────────────────────
def run_oof(X, y, meta: pd.DataFrame, blocks: pd.DataFrame, seed: int, bin_ms: int,
            window_len: int = clm.WINDOW_LEN, train_fn=tcn.train, k: int = fdm.K):
    """fold 별 학습 → OOF 확률. 반환: (oof DataFrame[sat, t_end_ms, block_id, fold, y, p], 모델 목록, fold 기록 목록)."""
    oof = meta.copy()
    oof["y"] = np.asarray(y, dtype=np.int8)
    oof["p"] = np.nan
    models, logs = [], []
    t = meta["t_end_ms"].to_numpy()
    for f in range(k):
        val = (meta["fold"] == f).to_numpy()
        excl = fdm.boundary_excluded(t, blocks, f, window_len, bin_ms)
        tr = ~val & ~excl
        model, hist = train_fn(X[tr], y[tr], X[val], y[val], seed)
        oof.loc[val, "p"] = tcn.predict_proba(model, X[val])
        models.append(model)
        logs.append({"fold": f, "n_train": int(tr.sum()), "n_val": int(val.sum()), "n_excluded_boundary": int((excl & ~val).sum()),
                     "n_train_pos": int(y[tr].sum()), "n_val_pos": int(y[val].sum()), **hist})
    return oof, models, logs


def deploy_epochs(logs: list) -> int:
    """배포 모델 epoch = fold best epoch 평균의 반올림(.5 는 올림)."""
    return int(np.floor(np.mean([g["best_epoch"] for g in logs]) + 0.5))


# ── gated / always-on 선택 ────────────────────────────────────
def wp_ticks(t_end_ms, means: dict, params: dict, bin_ms: int, nominal: int, watchpoints=GATE_CHANNELS) -> list:
    """코어로 배경·임계·판정까지 한 번 돌린 tick 목록(AP 값과 무관). 채널 = AI 입력 조합(게이트 채널 포함)."""
    det = stm.Detector(params, APConfig("gated", 1, 1), bin_ms, nominal, watchpoints=list(watchpoints))
    chs = list(params)
    cols = [np.asarray(means[c], dtype=np.float64).tolist() for c in chs]
    return [det.step_tick(t, {c: cols[j][i] for j, c in enumerate(chs)})
            for i, t in enumerate(np.asarray(t_end_ms, dtype=np.int64).tolist())]


def ap_run(ticks: list, cfg: APConfig, probs: dict, tau: float, bin_ms: int, watchpoints=GATE_CHANNELS):
    """저장 확률로 코어 actionpoint 만 다시 돌린다. 반환: (replay.Recorder, 게이트 열린 tick 수, 분류기 출력이 있던 tick 수)."""
    import replay
    if cfg.mode == "always_on_classifier":           # 실제 always-on AI 실행처럼 규칙 판정 없음(유효 관측일 = 추론 가능 tick)
        ticks = [dataclasses.replace(t, watch=None) for t in ticks]
    rec, n_open, n_out = replay.Recorder(bin_ms), 0, 0
    for tick, r in zip(ticks, stm.rerun_ap(ticks, cfg, clm.StoredClassifier(probs, tau), watchpoints)):
        tick.ap = r
        rec.add(tick)
        n_open += r.gate_open
        n_out += r.classifier_ran
    return rec, n_open, n_out


def search_rows(ticks: list, probs: dict, refs: pd.DataFrame, bin_ms: int, mode: str,
                gate_n_grid=GATE_N_GRID, m_grid=M_GRID, tau_grid=TAU_GRID, gate_close_grid=GATE_CLOSE_GRID) -> list:
    """위성 1기의 조합별 TP·FP·FN·유효 관측일(손라벨 기준). gated 는 게이트 닫힘 방식마다."""
    rows = []
    gcs = gate_close_grid if mode == "gated" else ["rule"]
    for gc, n, m, tau in itertools.product(gcs, gate_n_grid if mode == "gated" else [None], m_grid, tau_grid):
        cfg = APConfig(mode, n if n is not None else 1, m, gate_close=gc)
        rec, n_open, n_out = ap_run(ticks, cfg, probs, tau, bin_ms)
        _, ev, s = match.score(rec.alerts(), refs, REFERENCE_SET, rec.summary())
        tp = ev["verdict"] == "TP"
        rows.append({"mode": mode, "gate_close": gc if mode == "gated" else "", "gate_n": n, "alert_m": m, "tau": tau,
                     "tp": s["tp"], "fp": s["fp"], "fn": s["fn"], **{f"fp_{r}": s[f"fp_{r}"] for r in match.FP_REASONS},
                     "obs_days": rec.summary()["obs_days"], "n_alert_ticks": rec.n_alert_ticks, "n_ticks": rec.n_ticks,
                     "n_gate_open_ticks": n_open, "n_classifier_outputs": n_out,
                     "offsets": ev.loc[tp, "onset_offset_h"].tolist(),
                     **{f"offsets_{c}": ev.loc[tp, f"offset_{c}_h"].dropna().tolist() if f"offset_{c}_h" in ev else []
                        for c in ("begin", "flare")}})
    return rows


def pool_select(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """위성 행을 더해 지표를 다시 계산하고(묶음 소스) 선택 규칙으로 하나를 고른다."""
    keys = ["mode", "gate_close", "gate_n", "alert_m", "tau"]
    r = rows.copy()
    r["gate_n"] = r["gate_n"].fillna(0).astype(int)
    r["gate_close"] = r["gate_close"].fillna("") if "gate_close" in r else ""
    g = r.groupby(keys, as_index=False).agg(tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
                                            **{f"fp_{x}": (f"fp_{x}", "sum") for x in match.FP_REASONS},
                                            obs_days=("obs_days", "sum"), n_alert_ticks=("n_alert_ticks", "sum"),
                                            n_ticks=("n_ticks", "sum"), n_gate_open_ticks=("n_gate_open_ticks", "sum"),
                                            n_classifier_outputs=("n_classifier_outputs", "sum"),
                                            offsets=("offsets", lambda v: [o for x in v for o in x]),
                                            **{f"offsets_{c}": (f"offsets_{c}", lambda v: [o for x in v for o in x])
                                               for c in ("begin", "flare") if f"offsets_{c}" in r})
    m = pd.DataFrame([match.event_metrics(a.tp, a.fp, a.fn, a.obs_days) for a in g.itertuples()])
    g = pd.concat([g, m], axis=1)
    g["onset_offset_h_median"] = [float(np.median(o)) if o else np.nan for o in g["offsets"]]
    for c in ("begin", "flare"):                                    # 보조: 카탈로그 대응 이벤트의 GOES begin·flare 기준 지연
        if f"offsets_{c}" in g:
            g[f"offset_{c}_h_median"] = [float(np.median(o)) if o else np.nan for o in g.pop(f"offsets_{c}")]
    g["alert_occupancy_frac"] = g["n_alert_ticks"] / g["n_ticks"]
    g["ai_call_frac"] = g["n_gate_open_ticks"] / g["n_ticks"]         # AI 호출 비율(게이트 열린 tick ÷ 전체 tick)
    g = g.drop(columns="offsets")
    g["gate_close_rank"] = g["gate_close"].map({"rule": 0, "classifier": 1}).fillna(0).astype(int)
    best = g.sort_values(SELECT_ORDER, ascending=SELECT_ASC, na_position="last", kind="stable").iloc[0]
    return g, best


class RoutedClassifierWrapper(clm.ClassifierWrapper):
    """실제 리플레이 대조용: tick 이 속한 fold 의 모델(그 tick 을 학습하지 않은 모델)로 추론한다(OOF 와 같은 모델)."""

    def __init__(self, models: list, fold_of_tick, channels, tau, **kw):
        super().__init__(model=None, channels=channels, tau=tau, **kw)
        self.models = [tcn.TorchModel(m) for m in models]
        self.fold_of_tick = fold_of_tick

    def probability(self, tick):
        f = self.fold_of_tick(tick.t_end_ms)
        if f is None:
            return None
        self.model = self.models[f]
        return super().probability(tick)


class SwitchClassifierWrapper(clm.ClassifierWrapper):
    """정해진 시각에 AI 모델만 바꾼다(파인튜닝 조건: 2022-01-01 에 파인튜닝 모델로 교체, 검출기 상태·입력 버퍼는 이어짐).
    schedule: [(시작 시각 ms, torch 모델 또는 window → 확률 함수)], 시각 순. tick 시각이 시작 시각 이상인 마지막 모델로 추론한다.
    첫 시작 시각 전 tick 은 분류기 출력이 없다(None)."""

    def __init__(self, schedule: list, channels, tau, **kw):
        super().__init__(model=None, channels=channels, tau=tau, **kw)
        self.schedule = [(int(t), tcn.TorchModel(m) if isinstance(m, tcn.nn.Module) else m)
                         for t, m in sorted(schedule, key=lambda x: x[0])]

    def probability(self, tick):
        cur = [m for t, m in self.schedule if tick.t_end_ms >= t]
        if not cur:
            return None
        self.model = cur[-1]
        return super().probability(tick)
