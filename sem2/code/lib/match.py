"""Event-level scoring: one-to-one matching of alert onsets to reference events (hand labels or NOAA catalogue) and the derived metrics.

match.py -- 운용 수준 채점: 상태기계를 거친 경보 목록을 정답 집합과 일대일로 매칭한다.
Rule 과 TCN 에 똑같이 쓴다. 정답 집합(reference set)마다 따로 채점한다.

  hand_labels  onset±tol 안의 ALERT 가 onset TP. 그 ALERT 의 episode 해제가 end±tol 안이면 해제 확인.
  catalogue    begin±tol 안의 ALERT 가 onset TP(해제는 보지 않음).
배정 우선순위: ① 전체 매칭 수 최대 ② 그중 이른 ALERT 우선 ③ 동률이면 이른 ALERT 를 이른 이벤트에.
  ①② 는 매칭 가능한 ALERT 집합이 transversal matroid 이므로 ALERT 를 시각 순서로 보며 증가 경로가 있을 때만
  넣는 탐욕법으로 얻는다(최대 크기이면서 시각 순서로 가장 이른 집합). 이벤트별 탐욕 배정은 쓰지 않는다.
매칭 안 된 이벤트는 FN, 매칭 안 된 ALERT 는 FP. FP 사유: duplicate(어떤 이벤트의 ±tol 안),
  during_event(손라벨 onset~end 안), no_event(그 밖). 카탈로그에는 end 가 없어 during_event 가 없다.
  각각 "중복"·"이벤트 도중"·"이벤트 없음"이며 요약에 fp_<사유> 로 센다.
tick 수준 지표(진단, tick_metrics): 분류기 확률의 PR-AUC·ROC-AUC·Brier, tick 단위 TSS·HSS. 파라미터 선택에는 쓰지 않는다.
손라벨 시각은 그 표본이 든 bin 의 종료 시각(onboard_detector.resample.bin_end)으로 바꿔 매칭한다.
탐지 지연(ALERT − onset)과 해제 지연(해제 − end)은 라벨의 원래 표본 시각에서 잰다(본 결과).
카탈로그 이벤트에 대응하는 이벤트는 GOES begin_time·flare_time 기준 지연도 함께 남긴다(offset_begin_h, offset_flare_h, 보조).
카탈로그 채점은 begin = onset 이고, 손라벨 채점은 attach_catalogue 로 대응 카탈로그를 붙인 경우에만 채운다.
bin 시각 기준 지연도 *_bin_h 로 함께 남긴다. ALERT 시각은 bin 종료 시각이다.
카탈로그 begin 이 같은 행은 onset 하나로 센다(두 번째 행은 진행 중인 이벤트의 새 최대치).
가장 작은 ID 를 남기고 합친 ID 를 merged_ids 에 적는다. 카탈로그 파일은 바꾸지 않는다.
시각은 UTC ms, 지연은 h.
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

from onboard_detector.resample import bin_end

TOL_H = 24.0                    # 매칭 허용 폭 ±tol [h]
TOL_INCLUSIVE = True            # ±tol 경계 포함(정확히 24시간 차이도 창 안)
CATALOGUE_BEGIN_TO_BIN = False  # 카탈로그 begin 은 bin 시각으로 바꾸지 않고 그대로 비교
H_MS = 3_600_000
FP_REASONS = ("duplicate", "during_event", "no_event")


def iso(ms) -> str:
    if ms is None or not np.isfinite(ms):
        return ""
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ── 일대일 배정 ──────────────────────────────────────────────
def _candidates(alert_ms, ref_ms, tol_ms) -> list[list[int]]:
    """ALERT 별 ±tol 안의 이벤트 index(이벤트 시각, 같으면 index 순)."""
    order = np.argsort(ref_ms, kind="stable")
    rs = np.asarray(ref_ms, dtype=np.int64)[order]
    a = np.asarray(alert_ms, dtype=np.int64)
    lo = np.searchsorted(rs, a - tol_ms, side="left" if TOL_INCLUSIVE else "right")
    hi = np.searchsorted(rs, a + tol_ms, side="right" if TOL_INCLUSIVE else "left")
    return [order[lo[i]:hi[i]].tolist() for i in range(len(a))]


def _augment(i, cand, owner, seen, banned) -> bool:
    for j in cand[i]:
        if j in seen or j in banned:
            continue
        seen.add(j)
        if j not in owner or _augment(owner[j], cand, owner, seen, banned):
            owner[j] = i
            return True
    return False


def _all_matchable(alerts, cand, banned) -> bool:
    owner = {}
    return all(_augment(i, cand, owner, set(), banned) for i in alerts)


def match_onsets(alert_ms, ref_ms, tol_ms: int) -> dict:
    """{ALERT index: 이벤트 index}. 우선순위 ①②③ 은 모듈 설명."""
    cand = _candidates(alert_ms, ref_ms, tol_ms)
    owner, chosen = {}, []
    for i in np.argsort(np.asarray(alert_ms, dtype=np.int64), kind="stable").tolist():
        if cand[i] and _augment(i, cand, owner, set(), frozenset()):
            chosen.append(i)
    pairs, used = {}, set()
    for n, i in enumerate(chosen):
        for j in cand[i]:
            if j not in used and _all_matchable(chosen[n + 1:], cand, used | {j}):
                pairs[i] = j
                used.add(j)
                break
    return pairs


# ── 정답 집합 ────────────────────────────────────────────────
def catalogue_refs(catalogue: pd.DataFrame, bin_ms: int) -> pd.DataFrame:
    """카탈로그 -> refs(ref_id, onset_ms, merged_ids, begin_ms, flare_ms). 같은 begin 은 onset 하나(flare 는 가장 작은 ID 행).
    end 는 없다. flare_time 이 없으면 flare_ms = nan."""
    t = pd.to_datetime(catalogue["begin_time"], utc=True).astype("int64").to_numpy() // 10**6
    begin = t.astype(np.float64)
    if CATALOGUE_BEGIN_TO_BIN:
        t = bin_end(t, bin_ms)
    fl = pd.to_datetime(catalogue["flare_time"], utc=True) if "flare_time" in catalogue else pd.Series(pd.NaT, index=catalogue.index)
    flare = np.where(fl.isna().to_numpy(), np.nan, fl.astype("int64").to_numpy() // 10**6).astype(np.float64)
    df = pd.DataFrame({"ref_id": catalogue["catalogue_id"].astype(int).to_numpy(), "onset_ms": t, "begin_ms": begin,
                       "flare_ms": flare})
    df = df.sort_values(["onset_ms", "ref_id"], kind="stable")
    df = (df.groupby("onset_ms", sort=False)
          .agg(ref_id=("ref_id", "first"), merged_ids=("ref_id", lambda v: ";".join(map(str, v))),
               begin_ms=("begin_ms", "first"), flare_ms=("flare_ms", "first"))
          .reset_index()[["ref_id", "onset_ms", "merged_ids", "begin_ms", "flare_ms"]])
    return df.reset_index(drop=True)


def attach_catalogue(refs: pd.DataFrame, crefs: pd.DataFrame, tol_h: float = TOL_H) -> pd.DataFrame:
    """손라벨 refs 에 대응 카탈로그(begin 이 onset ±tol 안이면 가장 가까운 것, 없으면 [onset, end] 안의 첫 begin)의
    catalogue_id·begin_ms·flare_ms 를 붙인다(보조 지연용). 없으면 nan."""
    out = refs.copy()
    on = out["onset_raw_ms"].to_numpy(dtype=np.float64) if "onset_raw_ms" in out else out["onset_ms"].to_numpy(dtype=np.float64)
    end_col = "end_raw_ms" if "end_raw_ms" in out else "end_ms" if "end_ms" in out else None
    en = out[end_col].to_numpy(dtype=np.float64) if end_col else np.full(len(out), np.nan)
    cb = crefs["begin_ms"].to_numpy(dtype=np.float64)
    ids, bg, fl = [], [], []
    for o, e in zip(on, en):
        d = np.abs(cb - o)
        near = np.flatnonzero(d <= tol_h * H_MS)
        inside = np.flatnonzero((cb >= o) & (cb <= e))
        j = near[np.argmin(d[near])] if len(near) else (inside[0] if len(inside) else None)
        ids.append(int(crefs["ref_id"].iat[j]) if j is not None else None)
        bg.append(cb[j] if j is not None else np.nan)
        fl.append(float(crefs["flare_ms"].iat[j]) if j is not None else np.nan)
    out["catalogue_id"] = pd.array(ids, dtype="Int64")
    out["begin_ms"], out["flare_ms"] = bg, fl
    return out


def hand_label_refs(labels: pd.DataFrame, bin_ms: int) -> pd.DataFrame:
    """손라벨 CSV(code/0_data/05_label_gui.py 형식) -> refs(ref_id, onset_ms, end_ms, n_peaks, unsure). onset 없는 행은 뺀다."""
    def raw(col):
        x = pd.to_datetime(labels[col].mask(labels[col] == ""), utc=True, format="ISO8601")
        return np.where(x.isna().to_numpy(), np.nan, x.astype("int64").to_numpy() // 10**6).astype(np.float64)

    def to_bin(v):
        return np.where(np.isfinite(v), bin_end(np.nan_to_num(v).astype(np.int64), bin_ms), np.nan).astype(np.float64)

    onset_raw, end_raw = raw("onset"), raw("end")
    onset, end = to_bin(onset_raw), to_bin(end_raw)
    peaks = labels["peaks"].fillna("").astype(str)
    df = pd.DataFrame({"ref_id": labels["event_id"].astype(int).to_numpy(), "onset_ms": onset, "end_ms": end,
                       "onset_raw_ms": onset_raw, "end_raw_ms": end_raw,
                       "n_peaks": [len([p for p in s.split(";") if p]) for s in peaks],
                       "unsure": labels["unsure"].astype(str).str.lower().eq("true").to_numpy()})
    df = df[np.isfinite(df["onset_ms"])].copy()
    df["onset_ms"] = df["onset_ms"].astype(np.int64)
    return df.reset_index(drop=True)


def in_periods(ms, periods) -> np.ndarray:
    """periods: [(start_ms, end_ms)], [start, end)."""
    ms = np.asarray(ms, dtype=np.float64)
    out = np.zeros(len(ms), dtype=bool)
    for a, b in periods:
        out |= (ms >= a) & (ms < b)
    return out


# ── 채점 ─────────────────────────────────────────────────────
def score(alerts: pd.DataFrame, refs: pd.DataFrame, reference_set: str, obs: dict, tol_h: float = TOL_H):
    """alerts: alert_id, alert_ms, cleared_ms(NaN = 해제 없음). refs: ref_id, onset_ms[, end_ms, n_peaks, unsure].
    obs: replay.Recorder.summary() 형태(obs_days = 판정 가능한 tick ÷ 하루 tick, alert_occupancy_h, n_ticks,
    n_alert_ticks).
    반환: (경보별 판정, 이벤트별 판정, 요약 dict)."""
    tol = int(round(tol_h * H_MS))
    a_ms = alerts["alert_ms"].to_numpy(dtype=np.int64)
    r_ms = refs["onset_ms"].to_numpy(dtype=np.int64)
    pairs = match_onsets(a_ms, r_ms, tol)
    by_ref = {j: i for i, j in pairs.items()}
    cand = _candidates(a_ms, r_ms, tol)
    has_end = "end_ms" in refs
    ends = refs["end_ms"].to_numpy(dtype=np.float64) if has_end else np.full(len(refs), np.nan)
    on_raw = refs["onset_raw_ms"].to_numpy(dtype=np.float64) if "onset_raw_ms" in refs else r_ms.astype(np.float64)
    end_raw = refs["end_raw_ms"].to_numpy(dtype=np.float64) if "end_raw_ms" in refs else ends

    a_rows = []
    for i in range(len(alerts)):
        if i in pairs:
            a_rows.append({"matched_id": int(refs["ref_id"].iat[pairs[i]]), "verdict": "TP", "fp_reason": ""})
            continue
        if cand[i]:
            reason = "duplicate"
        elif np.any((r_ms <= a_ms[i]) & (a_ms[i] <= ends)):
            reason = "during_event"
        else:
            reason = "no_event"
        a_rows.append({"matched_id": None, "verdict": "FP", "fp_reason": reason})
    a_log = pd.DataFrame(a_rows, columns=["matched_id", "verdict", "fp_reason"]).astype({"matched_id": "Int64"})
    a_log.insert(0, "alert_id", alerts["alert_id"].to_numpy())

    e_rows = []
    for j in range(len(refs)):
        r = {"ref_id": int(refs["ref_id"].iat[j]), "onset_utc": iso(r_ms[j]), "end_utc": iso(ends[j]) if has_end else "",
             "n_peaks": int(refs["n_peaks"].iat[j]) if "n_peaks" in refs else None,
             "unsure": bool(refs["unsure"].iat[j]) if "unsure" in refs else None,
             "merged_ids": refs["merged_ids"].iat[j] if "merged_ids" in refs else "",
             "verdict": "FN", "alert_id": None, "alert_utc": "", "onset_offset_h": np.nan, "onset_offset_bin_h": np.nan,
             "cleared_utc": "", "release_offset_h": np.nan, "release_offset_bin_h": np.nan, "release_confirmed": None}
        if j in by_ref:
            i = by_ref[j]
            c = alerts["cleared_ms"].iat[i]
            r.update({"verdict": "TP", "alert_id": int(alerts["alert_id"].iat[i]), "alert_utc": iso(a_ms[i]),
                      "onset_offset_h": (a_ms[i] - on_raw[j]) / H_MS, "onset_offset_bin_h": (a_ms[i] - r_ms[j]) / H_MS,
                      "cleared_utc": iso(c)})
            if has_end and np.isfinite(ends[j]):
                off = (c - ends[j]) / H_MS if np.isfinite(c) else np.nan
                r["release_offset_bin_h"] = off
                r["release_offset_h"] = (c - end_raw[j]) / H_MS if np.isfinite(c) else np.nan
                r["release_confirmed"] = bool(np.isfinite(off) and (abs(off) <= tol_h if TOL_INCLUSIVE else abs(off) < tol_h))
        e_rows.append(r)
    ev = pd.DataFrame(e_rows, columns=["ref_id", "onset_utc", "end_utc", "n_peaks", "unsure", "merged_ids", "verdict",
                                       "alert_id", "alert_utc", "onset_offset_h", "onset_offset_bin_h", "cleared_utc",
                                       "release_offset_h", "release_offset_bin_h", "release_confirmed"]
                      ).astype({"alert_id": "Int64", "onset_offset_h": float, "onset_offset_bin_h": float,
                                "release_offset_h": float, "release_offset_bin_h": float})
    if "begin_ms" in refs:                                       # 보조: GOES begin_time·flare_time 기준 지연(카탈로그 대응 이벤트만)
        tp_alert = np.array([a_ms[by_ref[j]] if j in by_ref else np.nan for j in range(len(refs))], dtype=np.float64)
        ev["catalogue_id"] = refs["catalogue_id"].to_numpy() if "catalogue_id" in refs else refs["ref_id"].to_numpy()
        ev["offset_begin_h"] = (tp_alert - refs["begin_ms"].to_numpy(dtype=np.float64)) / H_MS
        ev["offset_flare_h"] = (tp_alert - refs["flare_ms"].to_numpy(dtype=np.float64)) / H_MS
    return a_log, ev, summarize(a_log, ev, reference_set, obs, tol_h, has_end)


def boundary_events(refs: pd.DataFrame, a_ms: int, b_ms: int, tol_h: float = TOL_H) -> np.ndarray:
    """시험 경계(a, b) 에서 tol 안에 onset 이 있는 이벤트(±tol 매칭 창이 경계 밖으로 잘림)."""
    tol = int(round(tol_h * H_MS))
    on = refs["onset_ms"].to_numpy(dtype=np.int64)
    near = lambda x: (np.abs(on - x) <= tol) if TOL_INCLUSIVE else (np.abs(on - x) < tol)
    return near(a_ms) | near(b_ms)


def score_period(alerts: pd.DataFrame, refs: pd.DataFrame, reference_set: str, obs: dict, a_ms: int, b_ms: int,
                 tol_h: float = TOL_H):
    """시험 경계 처리: 검출기는 끊지 않고 돌린 경보 목록을 받고 채점만 (a, b] 로 자른다.
    경계에서 tol 안에 onset 이 있는 이벤트는 주 채점에서 빼고(excluded 로 따로 냄), 그 이벤트 ±tol 안의 경보도 FP 로 세지 않는다.
    유효 관측일·ALERT 점유는 obs 로 받는다(replay.Recorder(period=(a, b)) 가 경계 안 tick 만 센다).
    반환: (경보별 판정, 이벤트별 판정, 요약, 뺀 이벤트 표)."""
    tol = int(round(tol_h * H_MS))
    bnd = boundary_events(refs, a_ms, b_ms, tol_h)
    on = refs["onset_ms"].to_numpy(dtype=np.int64)
    main = refs[((on > a_ms) & (on <= b_ms)) & ~bnd].reset_index(drop=True)
    excl = refs[bnd].reset_index(drop=True)
    t = alerts["alert_ms"].to_numpy(dtype=np.int64)
    keep = (t > a_ms) & (t <= b_ms)
    for x in excl["onset_ms"].to_numpy(dtype=np.int64):
        keep &= ~((np.abs(t - x) <= tol) if TOL_INCLUSIVE else (np.abs(t - x) < tol))
    a_log, ev, s = score(alerts[keep].reset_index(drop=True), main, reference_set, obs, tol_h)
    s.update({"period_start_ms": int(a_ms), "period_end_ms": int(b_ms), "n_boundary_excluded": int(len(excl))})
    return a_log, ev, s, excl.assign(excluded_reason="경계 ±tol 안 onset")


def event_metrics(tp: int, fp: int, fn: int, obs_days: float) -> dict:
    """이벤트 수준 지표. TN 이 없으므로 TSS·HSS 는 내지 않는다. 분모가 0 이면 nan."""
    def ratio(a, b):
        return a / b if b else np.nan
    prec = ratio(tp, tp + fp)
    return {"pod": ratio(tp, tp + fn), "precision": prec, "far": 1 - prec, "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "csi": ratio(tp, tp + fp + fn), "miss_rate": ratio(fn, tp + fn), "fp_per_obs_day": ratio(fp, obs_days)}


def split_realerts(alerts: pd.DataFrame, refs: pd.DataFrame, a_log: pd.DataFrame,
                   obs_days: float):
    """Add interval-based alarm burden without changing the onset one-to-one assignment.

    Only an unmatched alert inside a labelled interval with an earlier alarm assigned
    to that same event is a re-alert. A late first alarm remains an FP and the missed
    onset remains an FN. An early matched TP counts as the event's first alarm even
    when it precedes the labelled interval. Overlap ownership is deterministic:
    previously alarmed event first, then latest onset, then lowest reference ID.
    No peak-based extra TP and no time clustering are introduced.

    The re-alert-excluded score is an additional, explicitly named metric, not a
    replacement for the strict score. All excluded re-alerts remain in the log.
    Pass the SAME period/boundary-filtered refs and a_log as used by score_period.
    """
    if "end_ms" not in refs:
        raise ValueError("re-alert separation requires labelled event ends")
    log = a_log.merge(alerts[["alert_id", "alert_ms", "cleared_ms"]], on="alert_id", validate="one_to_one")
    log = log.sort_values(["alert_ms", "alert_id"], kind="stable").reset_index(drop=True)
    r = refs.sort_values(["onset_ms", "ref_id"], kind="stable").reset_index(drop=True)
    seen, kinds, owners = set(), [], []
    for row in log.itertuples():
        inside = r[(r.onset_ms <= row.alert_ms) & (row.alert_ms <= r.end_ms)]
        if row.verdict == "TP":
            owner, kind = int(row.matched_id), "matched_first"
        elif len(inside):
            prior = inside[inside.ref_id.isin(seen)]
            candidates = prior if len(prior) else inside
            chosen = candidates.sort_values(["onset_ms", "ref_id"], ascending=[False, True]).iloc[0]
            owner = int(chosen.ref_id)
            kind = "in_event_realert" if owner in seen else "in_event_first_unmatched"
        else:
            owner, kind = None, "outside_event_fp"
        if owner is not None:
            seen.add(owner)
        kinds.append(kind)
        owners.append(owner)
    log["alarm_role"] = kinds
    log["event_owner"] = pd.array(owners, dtype="Int64")
    counts = {k: int((log.alarm_role == k).sum()) for k in
              ("matched_first", "in_event_realert", "in_event_first_unmatched", "outside_event_fp")}
    tp = int((log.verdict == "TP").sum())
    fp, fn = len(log) - tp, len(refs) - tp
    strict = event_metrics(tp, fp, fn, obs_days)
    operational = event_metrics(tp, fp - counts["in_event_realert"], fn, obs_days)
    summary = {**counts, "tp": tp, "fp": fp, "fn": fn,
               **{f"strict_{k}": v for k, v in strict.items()},
               **{f"realert_excluded_{k}": v for k, v in operational.items()},
               "scoring_version": "onset_1to1_plus_interval_realerts_v1"}
    return log, summary


def contingency(y, yhat) -> dict:
    """tick 단위 2×2 표: hits a, false alarms b, misses c, correct negatives d."""
    y, yhat = np.asarray(y, dtype=bool), np.asarray(yhat, dtype=bool)
    return {"a": int((y & yhat).sum()), "b": int((~y & yhat).sum()), "c": int((y & ~yhat).sum()), "d": int((~y & ~yhat).sum())}


def tss_hss(a: int, b: int, c: int, d: int) -> dict:
    """TSS = POD − POFD, HSS = 2(ad − bc) / ((a+c)(c+d) + (a+b)(b+d)) (Jolliffe & Stephenson 2012). 분모가 0 이면 nan."""
    pod = a / (a + c) if a + c else np.nan
    pofd = b / (b + d) if b + d else np.nan
    den = (a + c) * (c + d) + (a + b) * (b + d)
    return {"tss": pod - pofd, "hss": 2 * (a * d - b * c) / den if den else np.nan}


def tick_metrics(y, p=None, positive=None, tau: float | None = None) -> dict:
    """tick 수준 지표(진단). y: tick 표적(손라벨 nowcast, 0/1).
    분류기: p(확률) → PR-AUC(average precision), ROC-AUC, Brier, p ≥ tau 의 TSS·HSS. 규칙: positive(bin 임계 초과 여부) → TSS·HSS.
    nan 확률(분류기 출력 없음)이나 판정 없는 tick 은 빼고 센다. 양성·음성이 한쪽뿐이면 AUC 는 nan."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y, dtype=np.float64)
    if p is not None:
        p = np.asarray(p, dtype=np.float64)
        k = np.isfinite(p) & np.isfinite(y)
        yy, pp = y[k].astype(bool), p[k]
        both = 0 < yy.sum() < len(yy)
        out = {"n_ticks": int(k.sum()), "n_pos": int(yy.sum()),
               "pr_auc": float(average_precision_score(yy, pp)) if both else np.nan,
               "roc_auc": float(roc_auc_score(yy, pp)) if both else np.nan,
               "brier": float(np.mean((pp - yy) ** 2)) if len(yy) else np.nan, "tau": tau}
        if tau is not None:
            ct = contingency(yy, pp >= tau)
            out.update(ct, **tss_hss(**ct))
        return out
    pos = np.asarray(positive, dtype=np.float64)
    k = np.isfinite(pos) & np.isfinite(y)
    ct = contingency(y[k].astype(bool), pos[k].astype(bool))
    return {"n_ticks": int(k.sum()), "n_pos": int(y[k].sum()), **ct, **tss_hss(**ct)}


def summarize(a_log, ev, reference_set, obs, tol_h, has_end) -> dict:
    tp = int((ev["verdict"] == "TP").sum())
    fn = int((ev["verdict"] == "FN").sum())
    fp = int((a_log["verdict"] == "FP").sum())
    off = ev.loc[ev["verdict"] == "TP", "onset_offset_h"]
    s = {"reference_set": reference_set, "tol_h": tol_h, "n_events": tp + fn, "tp": tp, "fn": fn, "fp": fp}
    s.update({f"fp_{k}": int((a_log["fp_reason"] == k).sum()) for k in FP_REASONS})
    s.update(event_metrics(tp, fp, fn, obs.get("obs_days", np.nan)))
    off_bin = ev.loc[ev["verdict"] == "TP", "onset_offset_bin_h"]
    s.update({"onset_offset_h_median": float(off.median()) if len(off) else np.nan,
              "onset_offset_bin_h_median": float(off_bin.median()) if len(off_bin) else np.nan,
              **{f"{c}_median": float(ev.loc[ev["verdict"] == "TP", c].median()) if c in ev and ev.loc[ev["verdict"] == "TP", c].notna().any()
                 else np.nan for c in ("offset_begin_h", "offset_flare_h")},
              "obs_days": obs.get("obs_days", np.nan),
              "alert_occupancy_h": obs.get("alert_occupancy_h", np.nan),
              "alert_occupancy_frac": obs["n_alert_ticks"] / obs["n_ticks"] if obs.get("n_ticks") else np.nan})
    if has_end:
        rel = ev.loc[ev["verdict"] == "TP", "release_offset_h"]
        rel_bin = ev.loc[ev["verdict"] == "TP", "release_offset_bin_h"]
        s.update({"n_release_confirmed": int((ev["release_confirmed"] == True).sum()),   # noqa: E712 (None 제외)
                  "release_offset_h_median": float(rel.median()) if rel.notna().any() else np.nan,
                  "release_offset_bin_h_median": float(rel_bin.median()) if rel_bin.notna().any() else np.nan})
    return s


def envelope(grid: pd.DataFrame, axes: list, order: list, ascending: list) -> pd.DataFrame:
    """trade-off 포락선: 축마다 그 값에서 나머지 축을 최적으로 둔 행(선택 규칙 순서 order·ascending 로 1등).
    반환 열: param, value + 그 행의 모든 열."""
    rows = []
    for param in axes:
        for v, g in grid.groupby(param, sort=True):
            best = g.sort_values(order, ascending=ascending, na_position="last", kind="stable").iloc[0]
            rows.append({"param": param, "value": v, **best.to_dict()})
    return pd.DataFrame(rows)


def by_n_peaks(ev: pd.DataFrame) -> pd.DataFrame:
    """peak 수별 이벤트 recall 과 탐지 지연(FP 는 군에 배분하지 않으므로 F1 은 내지 않음)."""
    rows = []
    for k, g in ev.groupby("n_peaks"):
        tp = g["verdict"] == "TP"
        rows.append({"n_peaks": int(k), "n_events": len(g), "tp": int(tp.sum()), "pod": tp.mean(),
                     "onset_offset_h_median": g.loc[tp, "onset_offset_h"].median()})
    return pd.DataFrame(rows, columns=["n_peaks", "n_events", "tp", "pod", "onset_offset_h_median"])


def alert_log_sheet(alerts: pd.DataFrame, per_set: dict) -> pd.DataFrame:
    """경보 로그: ALERT 와 ALERT_CLEARED 를 시각 순서로. per_set: {reference_set: (경보별 판정, 이벤트별 판정)}.
    시각 4종: bin 종료(time_utc, 탐지 지연 기준), bin 확정(자료 시간, 원래 표본 입력일 때),
    판정·명령 송신(벽시계, Jetson 에서만 채움)."""
    def get(col, i):
        return alerts[col].iat[i] if col in alerts else np.nan

    rows = []
    for i in range(len(alerts)):
        aid, a, c = int(alerts["alert_id"].iat[i]), alerts["alert_ms"].iat[i], alerts["cleared_ms"].iat[i]
        r = {"t_ms": a, "time_utc": iso(a), "bin_confirmed_utc": iso(get("alert_confirm_ms", i)),
             "decision_utc": "", "command_sent_utc": "", "kind": "ALERT", "alert_id": aid}
        for name, (a_log, _) in per_set.items():
            row = a_log.iloc[i]
            r.update({f"{name}_id": row["matched_id"], f"{name}_verdict": row["verdict"],
                      f"{name}_fp_reason": row["fp_reason"]})
        rows.append(r)
        if np.isfinite(c):
            r2 = {"t_ms": c, "time_utc": iso(c), "bin_confirmed_utc": iso(get("cleared_confirm_ms", i)),
                  "decision_utc": "", "command_sent_utc": "", "kind": "ALERT_CLEARED", "alert_id": aid}
            for name, (_, ev) in per_set.items():
                hit = ev[ev["alert_id"] == aid]
                ok = hit["release_confirmed"].iat[0] if len(hit) else None
                if isinstance(ok, (bool, np.bool_)):
                    r2[f"{name}_id"] = int(hit["ref_id"].iat[0])
                    r2[f"{name}_verdict"] = "release_confirmed" if ok else "release_outside_tol"
            rows.append(r2)
    df = pd.DataFrame(rows)
    return df.sort_values(["t_ms", "kind"], kind="stable").drop(columns="t_ms").reset_index(drop=True) if len(df) else df


def write_excel(path, log: pd.DataFrame, events: dict, summary: pd.DataFrame, peaks: dict) -> None:
    """시트: alert_log, events_<set>, summary, n_peaks_<set>."""
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        log.to_excel(xw, sheet_name="alert_log", index=False)
        for name, ev in events.items():
            ev.to_excel(xw, sheet_name=f"events_{name}"[:31], index=False)
        summary.to_excel(xw, sheet_name="summary", index=False)
        for name, pk in peaks.items():
            pk.to_excel(xw, sheet_name=f"n_peaks_{name}"[:31], index=False)
