"""Score other detectors against their own hand labels (same scoring as Metop-C): label-free Rule recipe, tuned Rule, and transferred / fine-tuned TCN.
다른 검출기를 손라벨로 채점: 연도별 OOF 와 사건 수 k 개 튜닝, 작은 사건 빼고 학습.
NOAA 목록 채점(정지궤도 기준)을 쓰지 않고, Metop-C 와 같은 채점(손라벨 onset ±24 h 1:1, 경보 시작)으로 검출기들을 같은 규칙으로 비교한다.
  센서·라벨(other_detectors/data/labels/, 커밋된 판만 읽음): 기본 셋 = 궤도 종류마다 하나 PROBA-1 SREM S14(저궤도), LRO CRaTER GOOD(달),
            GPS ns56 P2(GPS 궤도), 라벨 2019-01-01 ~ 자료 끝(2026 포함, Metop-C 시험이 2026-09 까지인 것과 같게).
            REACH-136 W 는 --sensors 로만(자료 2022-10 부터, 2025-04 부터 센서 이상 → 라벨 2023-01 ~ 2025-03).
  라벨을 쓰는 방법은 모두 같은 격자 전체로, 학습 자료와 같은 구간에서 고른다: Rule = RULE_GRID 648, TCN 운용점 = 원고 진입 격자 490.
  A. 연도별 OOF(주 결과, 'OOF' 구간): 라벨 기간의 해마다 한 겹 — 나머지 해로 고르거나 학습하고 그 해를 채점, 겹들의 경보를 모아 라벨 기간 전체로 한 번에.
       Rule 튜닝 / TCN 그대로 + 운용점 / TCN 파인튜닝 / TCN 사전학습 없음 / Rule 튜닝(작은 사건 빼고) / TCN 파인튜닝(작은 사건 빼고),
       비교: 무라벨 레시피(고른 것·안 고른 것), TCN 그대로(원고 운용점), Rule 라벨 전체로 고른 값(시험 포함, 상한 참고).
  B. 사건 수(운용 측면, 'ramp' 구간): 2019 부터 시간순 앞의 k 개 사건, 사건마다 onset − 10 일 ~ end + 10 일 창을 합친 자료로
       Rule 튜닝 / TCN 그대로 + 운용점 / TCN 파인튜닝, k = 1, 3, 5, 10, 15, 30. 시험은 2024-01 ~ 라벨 끝으로 고정, 창이 2024 를 넘는 사건은 안 씀('사건 부족').
  작은 사건 = 원고 Metop-C 와 같은 방법을 검출기마다: 세기(사건 중 15분 평균의 중앙값 ÷ onset 앞 24 h 중앙값, sem2 metopc_run.event_intensity)가
       그 검출기 라벨 기간 사건들의 아래 1/3(원고 1.2 는 6기 전체 3분위 경계). 라벨 비고의 small 은 빠진 것이 있을 수 있어 정량 기준을 쓴다 —
       비고 small 23 개 중 21 개가 아래 1/3(경계 CRaTER 1.18, GPS 1.14, PROBA-1 1.35, 검출기마다 manifest 에 기록). 비고는 확인용(note_small 열)으로만.
       '빼고' = TCN 은 마지막 tick 이 작은 사건 안인 창을 학습에서 뺌(sem2 train_full --small 과 같은 방식), 튜닝 채점에서는 작은 사건과
       그 ±24 h 안의 경보를 뺌(Rule 격자·TCN 운용점 모두). 시험 채점은 언제나 모든 사건.
  결측 규칙 = 배포 표(코어 v4)의 통일 결측 규칙(recipe_core.table 의 기본값은 이 규칙을 끈 표라 GAP_V4 를 명시해 넘긴다 — 끄면 gated 가 풀리지 않는다):
       배경 이월 1 일, 결측 만료 96 tick(24 h), gated 배경 고정 상한 288 tick(3 일) — GAP_V4·FREEZE_V4.
  채점: 기본 = 엄격(onset ±24 h 1:1, 원고와 같음 — 고르기·튜닝도 이것으로). 보조(작은 사건 POD 처럼): 첫 경보가 맞은 사건 안
       (라벨 onset ~ end)에서 나중에 울린 경보 = 재경보 수와 재경보를 뺀 F1(원고 Supplement 견고성 표의 '사건 안 재경보'·match.split_realerts 와 같은 정의).
  Rule(판정 코어 C, 표 칸: bg_min_frac BG_MIN_FRAC(0.75, Metop-C 와 같게), obs 0.75, floor 는 자료별, 결측은 GAP_V4):
    레시피 — 무라벨, 첫 7일 궤도 스펙트럼 피크비 > uni_switch.THRESH 이면 저궤도(k 1.0, D 0.1, 24·0.6 / 8·0.2), 아니면 매끄러운(k 0.0, D SMOOTH_D, 24·0.8 / 16·0.2).
             매끄러운 레시피의 여유 SMOOTH_D 는 손라벨 채점에 맞춘 0.1 dex(NOAA 목록의 큰 사건용 값은 0.6).
    튜닝   — RULE_GRID(결과 보기 전에 정함, 두 레시피 점 포함)에서 손라벨 F1 최대(같으면 POD 높은, FP 적은, 고른 레시피와 다른 값이 적은, 격자 앞 순).
  TCN: Metop 배포 모델(sem2 results/training_full_1015/all5/madlog_W1_win40/seed0–2) 그대로 / 파인튜닝(tcn.finetune: 전 층, lr 1e-4, 배포 epoch,
       조기종료 없음) / 사전학습 없음(tcn.train_epochs: 무작위 초기화, lr 1e-3, 같은 epoch). 표적 = 손라벨 onset–end(nowcast 표적).
       입력 z 는 C 코어 'TCN 그대로' 표의 m·s, 경보 운용점은 원고 상시 TCN 운용점을 고른 진입 격자(kofn_tcn TSS × TS × QS)에서 학습 구간으로 고름
       (동점이면 원고 운용점에 가까운 것), 'TCN 그대로' 만 원고 운용점 그대로.
출력: results/transfer_hand_1202/<커밋 8자리>/{metrics_<센서>.csv, rule_grid_<센서>.csv, manifest_<센서>.json}, --merge 로 summary.md
      논문 생성기가 읽을 결과 폴더 이름은 results/transfer_hand_1202/sources.json 에 적힌다(register).
      손라벨은 git 에 커밋된 판(HEAD)을 읽고 출력 폴더 이름도 커밋 해시이므로 git 저장소 안에서 돌려야 한다.
Usage (from other_detectors/): python code/1_eval/10_transfer_hand.py [--sensors PROBA-1,CRaTER,...] [--workers 12] [--threads 6]
       센서마다 따로 돌리고(병렬) 끝나면 ... --merge results/transfer_hand_1202/<커밋>
       그 밖의 실행(--dev-oof 개발 OOF, --asis Metop-C 그대로, --ramp-year 한 해 부분 튜닝, --rule-dev, --check-core, --check-span)은
       --help 와 각 함수 설명을 본다. 결과는 results/transfer_hand_1202/<커밋 8자리>_dev/ 아래.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

import recipe_core as RC  # noqa: E402
import uni as U  # noqa: E402
import uni_more as UM  # noqa: E402
import uni_recipe as R  # noqa: E402
import uni_switch as SW  # noqa: E402
import match  # noqa: E402
from opselect import (DEV_K, GAP_V4, GATED_K, GATED_N, GATED_TAU, ai_engine_starts, gated_candidates,  # noqa: E402,F401  선택 함수는 sem2/code/lib/opselect.py
                      gated_engine_select, gated_engine_starts, rule_engine_select, same_starts, score_wins, select_dev, zseries,
                      rule_engine_episodes, select_ai_grid, select_gated_grid, select_rule_grid, GRID)


SOURCES = _EW / "other_detectors" / "results" / "transfer_hand_1202" / "sources.json"   # 원고가 쓰는 결과 폴더 목록(생성기는 이것만 읽음)


def register(kind, folder, sensor, what):
    """원고 생성기가 읽을 결과 폴더를 sources.json 에 적는다(폴더 이름을 생성기 코드에 박아 두지 않게).
    kind = recipe | asis | runs. runs 는 (폴더, 센서, 무엇) 줄을 더하고 같은 (센서, 무엇) 의 먼저 있던 줄은 지운다."""
    import opselect as _OS
    if _OS.PICK != "best":                                             # 기본(best)만 원고 출처. --pick band 는 비교용 규칙이라 적지 않는다
        print(f"--pick {_OS.PICK} 이라 sources.json 에 적지 않음({sensor} {what})", flush=True)
        return
    s = json.loads(SOURCES.read_text(encoding="utf-8")) if SOURCES.exists() else {}
    if kind == "runs":
        rows = [r for r in s.get("runs", []) if not (r["sensor"] == sensor and r["what"] == what)]
        s["runs"] = rows + [dict(folder=Path(folder).name, sensor=sensor, what=what)]
    else:
        s[kind] = Path(folder).name
    SOURCES.write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def metop_ops():
    """Metop 배포 운용점(results/operating_points.json — 배포 표·펌웨어와 같은 파일). '… as Metop-C' 행이 쓴다."""
    return json.loads((_EW / "sem2/results/operating_points.json").read_text(encoding="utf-8"))

MULTI = _EW / "other_detectors"
LABELS = {"PROBA-1": ("srem/hand_labels_proba1_S14.csv", "2019-01-01", None),            # 라벨 파일, 라벨 시작, 라벨 끝(None = 자료 끝)
          "CRaTER": ("lro_crater/hand_labels_crater_GOOD.csv", "2019-01-01", None),
          "GPS ns56 P2": ("gps/hand_labels_gps_ns56_P2.csv", "2019-01-01", None),
          "REACH-136 W": ("reach/hand_labels_reach_v136_W.csv", "2023-01-01", "2025-03-31")}   # 2025-04 부터 센서 이상
DEFAULT_SENSORS = ("PROBA-1", "CRaTER", "GPS ns56 P2")             # 궤도 종류마다 하나(REACH 는 --sensors 로만)
SMOOTH_D = 0.1                                                     # 매끄러운 레시피 최소 여유[dex], 손라벨 채점용(NOAA 목록 큰 사건용은 0.6)
RECIPE_D = (0.0, 0.1, 0.3, 0.6)                                    # 레시피·1년 튜닝 Rule 격자의 최소 여유 D[dex](16_recipe_common_grid 와 같음)
GATED_D = RECIPE_D                                                  # 1년 튜닝 Rule-gated 게이트 임계의 D 도 공통 격자 D 와 같게(Metop 선택과 같은 값), --gated-D none 이면 D 없음
RECIPE_JSON = None                                                 # --recipe-json: 16_recipe_common_grid 의 recipe.json(없으면 아래 고정 레시피)
BG_MIN_FRAC = 0.75                                                 # 배경에 필요한 유효 tick 비율, Metop-C 배포 표(72/96)와 같게.
                                                                   # TCN 입력 z 는 원래 배포 표 기본값(0 → 3/4)이라 이 값과 무관(Rule 표에만 들어감)
K_EVENTS = (1, 3, 5, 10, 15, 30)                                   # ramp 구간의 튜닝 사건 수 k
RAMP_TEST = pd.Timestamp("2024-01-01")
RAMP_PAD = 10 * 86_400_000                                         # 사건 앞뒤 10 일 창
FREEZE_V4 = 288                                                    # gated 배경 고정 상한 288 tick(3 일)
# 창 길이는 탑재 코어의 이력 상한 SEP_WIN_CAP = 32 tick(8 h) 안에서(48 은 표 검사에서 거부됨)
RULE_GRID = dict(k=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0], D=[0.1, 0.3, 0.6], n=[8, 16, 24, 32], q=[0.4, 0.6, 0.8], ne=[4, 8, 16], qe=[0.2])
TCN_W = {k: metop_ops()["ai"][k] for k in ("ts", "T", "q", "te", "Te", "qe")}   # Metop 상시 TCN 운용점(운용점 파일에서 읽는다)
DEPLOY = _EW / "sem2/results/training_full_1015/all5/madlog_W1_win40"
BIN, H, DAY = 900_000, 3_600_000, 86_400_000
TOL = int(match.TOL_H * match.H_MS)
OUT = MULTI / "results" / "transfer_hand_1202"
ms = lambda ts: int(pd.Timestamp(ts).value // 10**6)
MODEL_ORDER = ["Rule recipe (selected)", "Rule recipe (other)", "TCN as is", "Rule tuned", "TCN as is + op tuned", "TCN fine-tuned",
               "TCN scratch", "Rule tuned (no small)", "TCN fine-tuned (no small)", "Rule tuned (all labels, in-sample)"]


# ---------------------------------------------------------------- 라벨·채점
def committed_labels(rel):
    p = MULTI / "data" / "labels" / rel
    repo = Path(subprocess.run(["git", "-C", str(p.parent), "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip())
    r = p.resolve().relative_to(repo.resolve()).as_posix()
    raw = subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{r}"], capture_output=True)
    if raw.returncode:
        raise SystemExit(f"커밋된 손라벨 없음: {r}")
    lab = pd.read_csv(io.BytesIO(raw.stdout), dtype=str, keep_default_na=False)
    refs = match.hand_label_refs(lab, BIN)
    note = dict(zip(lab.event_id.astype(int), lab.note.str.strip().str.lower()))
    out = refs[["onset_ms", "end_ms"]].astype(np.int64)
    out["note_small"] = refs.ref_id.map(note).eq("small").to_numpy()   # 비고의 small(확인용, 정의는 small_events)
    out["ext_end"] = out.end_ms.to_numpy()                       # 재경보 구간 = 라벨 onset ~ end(원고 Supplement 견고성 표의 '사건 안 재경보'와 같은 정의)
    return out.sort_values("onset_ms").reset_index(drop=True)


def label_period(name, d):
    """(시작, 끝) Timestamp. 끝이 None 이면 자료의 마지막 유효 tick 이 든 날."""
    _, a, b = LABELS[name]
    if b is None:
        te = d["te"].astype(np.int64)
        b = pd.Timestamp(int(te[np.isfinite(d["x"])][-1]), unit="ms").normalize()
    return pd.Timestamp(a), pd.Timestamp(b)


def small_events(refs, te, x, start, end):
    """원고와 같은 세기(sem2 metopc_run.event_intensity: 사건 중 15분 평균의 중앙값 ÷ onset 앞 24 h 의 중앙값)와 그 검출기 라벨 기간 사건들의
    아래 1/3 경계. → (small bool, 세기, 경계). 라벨 기간 밖 사건은 small 아님."""
    inten = []
    for on, en in zip(refs.onset_ms, refs.end_ms):
        pre, inev = x[(te > on - DAY) & (te <= on)], x[(te >= on) & (te <= en)]
        bg = np.nanmedian(pre) if np.isfinite(pre).any() else np.nan
        pk = np.nanmedian(inev) if np.isfinite(inev).any() else np.nan
        inten.append(pk / bg if np.isfinite(bg) and bg > 0 else np.nan)
    inten = np.array(inten)
    inside = ((refs.onset_ms > ms(start)) & (refs.onset_ms <= ms(end + pd.Timedelta(days=1)))).to_numpy() & np.isfinite(inten)
    edge = float(np.quantile(inten[inside], 1 / 3))
    return inside & (inten < edge), inten, edge


def score(te, st, refs, lo, hi, drop=None):
    return score_wins(te, st, refs, [(lo, hi)], drop)


def pooled(te, starts_by_year, refs, years):
    """겹마다 고른 설정의 경보 시작(그 겹 연도 안)을 모아 라벨 기간 전체로 한 번에 채점."""
    st = np.sort(np.concatenate([s for s in starts_by_year.values()])) if starts_by_year else np.array([], int)
    return score_wins(te, st, refs, list(years.values()))


def in_window(te, st, lo, hi):
    st = np.asarray(st, int)
    return st[(te[st] > lo) & (te[st] <= hi)] if len(st) else st


def windows(refs, start, end):
    """연도 겹, 사건 수 k 의 튜닝 구간 목록(사건마다 onset − 10 일 ~ end + 10 일을 합친 것, 없으면 None), ramp 시험 구간.
    k 개 = 2019 부터 시간순으로 앞의 k 개, 창 끝이 2024-01 을 넘는 사건은 쓰지 않는다(시험과 겹치지 않게)."""
    beg, fin = ms(start), ms(end + pd.Timedelta(days=1))
    years = {y: (max(beg, ms(f"{y}-01-01")), min(fin, ms(f"{y + 1}-01-01"))) for y in range(start.year, end.year + 1)}
    r = refs[(refs.onset_ms > beg) & (refs.end_ms + RAMP_PAD <= ms(RAMP_TEST))].reset_index(drop=True)
    ramp = {}
    for k in K_EVENTS:
        if len(r) < k:
            ramp[k] = None
            continue
        w = sorted((max(beg, int(a) - RAMP_PAD), int(b) + RAMP_PAD) for a, b in zip(r.onset_ms[:k], r.end_ms[:k]))
        merged = [list(w[0])]
        for a, b in w[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        ramp[k] = [tuple(m) for m in merged]
    return years, ramp, (ms(RAMP_TEST), fin)


# ---------------------------------------------------------------- Rule(C 코어)
def _rule_job(args):
    work, tag, floor, te, x, k, D, n, q, ne, qe = args
    RC.WORK = Path(work)
    cfg = RC.WORK / f"{tag}.bin"
    RC.table(cfg, 3, floor=floor, k=k, offset_min=D, bg_min_frac=BG_MIN_FRAC, **GAP_V4, entry_n=n, entry_q=q, release_n=ne, release_q=qe, obs=0.75)
    o = RC.core(tag, cfg, te, x)
    st, _ = RC.episodes(o["state"])
    for f in (cfg, RC.WORK / f"{tag}_ticks.bin", RC.WORK / f"{tag}_out.bin"):
        f.unlink(missing_ok=True)
    return st


def run_rule(d, k, D, n, q, ne, qe, tag, work):
    return _rule_job((str(work), tag, float(d["floor"]), d["te"].astype(np.int64), d["x"], k, D, n, q, ne, qe))


def recipe_of(d, fixed=False, orbit=None):
    """첫 7일 궤도 주기 피크비로 LEO/smooth. RECIPE_JSON 이 있으면(fixed 아님) 그 파일의 공통 격자 + D 레시피, 없으면 고정 레시피(uni_recipe 의 창 + SMOOTH_D).
    RECIPE_JSON 의 class_by 가 orbit 이면 궤도 종류로 나눈다(LEO·MEO = 궤도형 'LEO', 그 밖 smooth) — orbit = uni.SETS 의 궤도 칸."""
    te, y = d["te"], d["y"]
    t0 = te[np.flatnonzero(np.isfinite(d["s"]))[0]]
    ratio = SW.orbit_ratio(y[(te >= t0) & (te < t0 + 7 * U.DAY)])
    leo = bool(ratio > SW.THRESH)
    cls = "LEO" if leo else "smooth"
    if RECIPE_JSON and not fixed:
        J = json.loads(Path(RECIPE_JSON).read_text(encoding="utf-8"))
        if J.get("class_by") == "orbit":
            assert orbit, "class_by orbit 인데 궤도 종류가 없음"
            cls = "LEO" if orbit == "LEO" or orbit.startswith("MEO") else "smooth"
        r = J["new"][cls]
        return dict(recipe=cls, ratio=float(ratio), k=float(r["k"]), D=float(r["D"]), n=int(r["T"]) // 15, q=float(r["q"]),
                    ne=int(r["Te"]) // 15, qe=float(r["qe"]), source=str(RECIPE_JSON), class_by=J.get("class_by", "ratio"), orbit=orbit)
    k, D, (n, q, ne, qe) = (1.0, 0.1, R.LEO_P) if leo else (0.0, SMOOTH_D, R.SMOOTH_P)
    return dict(recipe=cls, ratio=float(ratio), k=k, D=D, n=n, q=q, ne=ne, qe=qe)


def other_recipe(rc):
    leo = rc["recipe"] != "LEO"
    k, D, (n, q, ne, qe) = (1.0, 0.1, R.LEO_P) if leo else (0.0, SMOOTH_D, R.SMOOTH_P)
    return dict(recipe="LEO" if leo else "smooth", k=k, D=D, n=n, q=q, ne=ne, qe=qe)


def pick(G, wins, dist):
    """격자에서 wins(창 이름들)의 tp·fp·fn 합으로 고른 조합 번호. 사건이 없으면 None."""
    s = G[G.window.isin(wins)].groupby("combo")[["tp", "fp", "fn", "n_events"]].sum().reset_index()
    if not len(s) or s.n_events.max() == 0:
        return None, np.nan
    s["f1z"] = (2 * s.tp / (2 * s.tp + s.fp + s.fn)).fillna(0)
    s["podz"] = (s.tp / s.n_events).fillna(0)
    s["dist"] = s.combo.map(dist)
    b = s.sort_values(["f1z", "podz", "fp", "dist", "combo"], ascending=[False, False, True, True, True]).iloc[0]
    return int(b.combo), float(b.f1z)


# ---------------------------------------------------------------- TCN(zseries 는 sem2/code/lib/opselect.py)
def tcn_alerts(p, c):
    import kofn_tcn as KT
    valid = np.isfinite(p)
    e = KT.cond(valid, p >= c["ts"], c["T"], c["q"])
    r = KT.cond_release(valid, p > c["te"], c["Te"], c["qe"])
    return np.asarray(KT.run_ai(e, r, len(p))[0], int)


def select_op(te, p, refs, wins, drop=None):
    """TCN 경보 운용점을 손라벨로 다시 고른다(Rule 격자 튜닝과 같은 대접). 진입 격자 = 원고에서 상시 TCN 운용점을 고른 kofn_tcn 의
    TSS × TS × QS, 해제는 원고 값. 고르는 순서 = F1, POD, FP 적은, 원고 운용점에 가까운, T 짧은, ts 높은. → (설정, 경보 시작, 튜닝 F1)"""
    import kofn_tcn as KT
    valid = np.isfinite(p)
    rel = KT.cond_release(valid, p > TCN_W["te"], TCN_W["Te"], TCN_W["qe"])
    best = None
    for ts, T, q in itertools.product(KT.TSS, KT.TS, KT.QS):
        st = np.asarray(KT.run_ai(KT.cond(valid, p >= ts, T, q), rel, len(p))[0], int)
        s = score_wins(te, st, refs, wins, drop)
        f1 = 0.0 if np.isnan(s["f1"]) else s["f1"]
        dist = (ts != TCN_W["ts"]) + (T != TCN_W["T"]) + (q != TCN_W["q"]) + abs(np.log(T / TCN_W["T"])) / 10
        key = (-f1, -(0.0 if np.isnan(s["pod"]) else s["pod"]), s["fp"], dist, T, -ts)
        if best is None or key < best[0]:
            best = (key, dict(TCN_W, ts=ts, T=T, q=q), st, f1)
    return best[1], best[2], best[3]


def tcn_rows(name, d, refs, small, years, ramp, ramp_test, work, seeds=(0, 1, 2)):
    import tcn
    import torch
    z, o = zseries(d, work)
    te = d["te"].astype(np.int64)
    ok = np.isfinite(z).astype(np.int64)
    run = np.convolve(ok, np.ones(40, np.int64), mode="valid")
    ends = np.flatnonzero(run == 40) + 39
    X = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 40)[ends - 39], dtype=np.float32)[:, None, :]
    y = np.zeros(len(te), np.int8)
    for a, b in zip(refs.onset_ms, refs.end_ms):
        y[(te >= a) & (te <= b)] = 1
    yw = y[ends]
    t_end, t_beg = te[ends], te[ends - 39]
    in_small = np.zeros(len(ends), bool)                          # 마지막 tick 이 작은 사건 안인 창(train_full --small 과 같음)
    for a, b in zip(refs.onset_ms[small], refs.end_ms[small]):
        in_small |= (t_end >= a) & (t_end <= b)
    allw = list(years.values())

    def proba(model):
        p = np.full(len(te), np.nan)
        model.eval()
        with torch.inference_mode():
            for i in range(0, len(X), 8192):
                p[ends[i:i + 8192]] = torch.softmax(model(torch.as_tensor(X[i:i + 8192])), dim=1)[:, 1].numpy()
        return p

    def inside(wins):
        k = np.zeros(len(ends), bool)
        for lo, hi in wins:
            k |= (t_beg > lo) & (t_end <= hi)
        return k

    rows = []

    def add(block, model, train, seed, res, **extra):
        rows.append(dict(sensor=name, block=block, model=model, train=train, seed=seed, **extra, **res))
        print(rows[-1], flush=True)

    drop = refs.onset_ms.to_numpy(np.int64)[small]
    for seed in seeds:
        base, meta = tcn.load(DEPLOY / f"seed{seed}" / "deploy.pt")
        epochs = int(meta.get("epochs", 13))
        p0_ = proba(base)
        st0 = tcn_alerts(p0_, TCN_W)                              # 무라벨 비교: 원고 운용점 그대로
        add("OOF", "TCN as is", "none", seed, score_wins(te, st0, refs, allw))
        add("ramp", "TCN as is", "none", seed, score_wins(te, st0, refs, [ramp_test]))
        # 라벨을 쓰는 방법은 모두 같은 격자로 — TCN 은 학습 자료와 같은 구간에서 운용점(진입 격자 전체)을 고른다(Rule 은 RULE_GRID 전체)
        for k_, w in ramp.items():                                # B. 사건 k 개(앞뒤 10 일 창)로 운용점·파인튜닝
            if w is None:
                for model in ("TCN as is + op tuned", "TCN fine-tuned"):
                    rows.append(dict(sensor=name, block="ramp", model=model, train=f"{k_} events", seed=seed, note="not enough events before 2024"))
                continue
            add("ramp", "TCN as is + op tuned", f"{k_} events", seed, score_wins(te, select_op(te, p0_, refs, w)[1], refs, [ramp_test]))
            m = inside(w)
            try:
                ft = tcn.finetune(base, X[m], yw[m], epochs, seed)
            except tcn.NoPositiveError:                           # 사건 구간에 결측 없는 40 tick 창이 하나도 없을 때
                rows.append(dict(sensor=name, block="ramp", model="TCN fine-tuned", train=f"{k_} events", seed=seed,
                                 note="no complete 40-tick window inside the labelled events")); continue
            add("ramp", "TCN fine-tuned", f"{k_} events", seed, score_wins(te, select_op(te, proba(ft), refs, w)[1], refs, [ramp_test]))
        # A. 연도별 OOF: 그 해와 겹치지 않는 창(시작·끝 모두 다른 해 안)으로 학습·운용점 선택, 그 해의 경보만 모아 한 번에 채점
        got = {kk: {} for kk in ("asis", "ft", "ft_ns", "sc")}
        for Y, (ylo, yhi) in years.items():
            tr = [w for y_, w in years.items() if y_ != Y]
            m = inside(tr)
            mn = m & ~in_small
            got["asis"][Y] = in_window(te, select_op(te, p0_, refs, tr)[1], ylo, yhi)
            got["ft"][Y] = in_window(te, select_op(te, proba(tcn.finetune(base, X[m], yw[m], epochs, seed)), refs, tr)[1], ylo, yhi)
            got["ft_ns"][Y] = in_window(te, select_op(te, proba(tcn.finetune(base, X[mn], yw[mn], epochs, seed)), refs, tr, drop)[1], ylo, yhi)
            got["sc"][Y] = in_window(te, select_op(te, proba(tcn.train_epochs(X[m], yw[m], epochs, seed)), refs, tr)[1], ylo, yhi)
        tr_name = f"{len(years)}-fold"
        for kk, model in (("asis", "TCN as is + op tuned"), ("ft", "TCN fine-tuned"), ("ft_ns", "TCN fine-tuned (no small)"), ("sc", "TCN scratch")):
            add("OOF", model, tr_name, seed, pooled(te, got[kk], refs, years))
    return rows


# ---------------------------------------------------------------- 개발 OOF(Metop 개발 OOF 와 같은 방법)
# 접기 = sem2 folds(사건 ±10 일 블록 + 21 일 조용한 블록, StratifiedGroupKFold 5, 경계 40 tick 제외), 접기마다 Metop 배포 모델에서
# 파인튜닝(배포 epoch). 운용점 = (1) Metop-C 배포 표 그대로, (2) Metop 개발 선택과 같은 절차(kofn_tcn: 접기 점수를 이은 OOF 점수에서
# 진입 격자 → 상위 TOP 진입의 해제 격자, 시드 0–2 평균 F1)로 한 번 고른 하나. 상한 참고 = 라벨 기간 전체로 한 번 학습한 모델에서 같은 절차
# (in-sample, Rule 'all labels, in-sample' 과 같은 대접). 판정은 기존 Python 탑재 코어(onboard_detector)에 Metop 배포 표의 floor 와
# 운용점만 바꿔(sem2/code/5_deploy/03_bundle_crater.py 와 같은 방식, tick 입력) — 상시 TCN 은 점수를 저장 점수로, Rule-gated 는 모델을 코어에 넣어(배경 고정 포함)
# 돌리고 OOF 는 그 접기 블록에서 시작한 경보만 모은다. Rule-gated 는 코어가 연속 조건만 받으므로 비율 100 %(q = qg = 1, qe = 0)만 고른다.
BUNDLE = _EW / "sem2/data/bundles/final"
def core_tables(mode, floor, op=None):
    """Metop 배포 표(final/<mode>)에서 floor·quantum·표본 간격(tick 입력: 표본 하나 = tick 하나)과, op 가 있으면 운용점만 바꾼다.
    op["te"] < 0 = Metop 격자의 (τ, 없음) 쌍: tau_start/tau_end 를 빼고 tau 만 — 코어는 그때 p ≥ τ 진입, p < τ 해제로 판정(actionpoint)."""
    import yaml
    from onboard_detector import tables as tbm
    w = yaml.safe_load((BUNDLE / mode / "watchpoint_table.yaml").read_text(encoding="utf-8"))
    a = yaml.safe_load((BUNDLE / mode / f"actionpoint_table_{mode}.yaml").read_text(encoding="utf-8"))
    w["sample_interval_s"]["value"] = 900
    for ch in w["watchpoints"].values():
        ch["floor"]["value"] = ch["quantum"]["value"] = float(floor)
    if op:
        import opselect as OS                                      # 배포 표(sem2/code/5_deploy/02_bundle_final.py)와 같은 대응
        OS.apply_op(w, a, "ai" if mode == "always_on_classifier" else "gated", op)
    return tbm.from_tables(w, a, mode)


def core_alert(tb, te, x, clf=None, fold=None):
    """기존 Python 탑재 코어로 tick 마다 ALERT 여부. fold(tick 마다 fold 번호, OOF)를 주면 분류기 모델(FoldModel)이 쓸 fold 만 tick 마다 정한다."""
    from onboard_detector.step import Detector
    from onboard_detector.actionpoint import ALERT
    det = Detector(dict(tb.channels), tb.ap, tb.bin_ms, tb.nominal, classifier=clf, watchpoints=tb.watchpoints,
                   classifier_inputs=tb.classifier_inputs, zero_frame_channel=tb.zero_frame_channel)
    if fold is None:
        return np.fromiter((det.step_tick(int(t), {"omni_p6": float(v)}).ap.state == ALERT for t, v in zip(te, x)), bool, len(te))
    fm, out = clf.model, np.zeros(len(te), bool)
    for i, (t, v) in enumerate(zip(te, x)):
        fm.fold = int(fold[i])
        out[i] = det.step_tick(int(t), {"omni_p6": float(v)}).ap.state == ALERT
    return out


def episodes_of(a):
    """경보 (시작 tick, 마지막 경보 tick)."""
    return np.flatnonzero(a & ~np.r_[False, a[:-1]]), np.flatnonzero(a & ~np.r_[a[1:], False])


# ---------------------------------------------------------------- 채점: 고른 운용점을 탑재 Python 코어(onboard_detector, C 코어와 경보 시작이 같음 —
# check_core)로 자료 처음부터 끝까지. Rule-gated 는 모델을 코어에 넣어 경보 중 배경 고정(상한 3 일)까지 코어가 하고, OOF 는 tick 마다
# 그 tick 을 학습에 쓰지 않은 fold 모델(FoldModel). core_span·check_span 은 라벨 기간 앞 30 일부터 돌려도 같은 경보가 나오는지 확인하는 데 쓴다.
CORE_WARM = 30 * DAY


def core_span(te, start, end):
    """코어를 돌릴 tick 범위: 라벨 기간 앞 CORE_WARM 부터 자료 끝까지(라벨 끝에서 자르면 걸쳐 있는 마지막 경보의 끝이 잘린다 — GPS 에서 그런 경우가 있다)."""
    return slice(int(np.searchsorted(te, ms(start) - CORE_WARM, side="right")), len(te))


class FoldModel:
    """코어의 분류기 모델 자리(ClassifierWrapper.model): fold 번호의 모델로 추론(-1 = 라벨 기간 밖 등 fold 없는 tick, 전체 학습 모델).
    같은 입력(float32 창, TorchModel 이 받는 그대로)은 다시 추론하지 않고 처음 값을 씀(같은 함수라 결과 같음)."""

    def __init__(self, models):
        import tcn
        self.tm = {int(f): tcn.TorchModel(m) for f, m in models.items()}
        self.fold, self.memo = -1, {}

    def __call__(self, w):
        k = (self.fold, np.asarray(w, dtype=np.float32).tobytes())
        p = self.memo.get(k)
        if p is None:
            p = self.memo[k] = self.tm[self.fold](w)
        return p


_CW = {}


def _core_init(floor, te, x, P, MP, meta, fold):
    """운용점 격자 작업자(spawn): 자료, 상시 TCN 저장 점수 P{시드: 배열}, Rule-gated 가중치 경로 MP{시드: {fold: 경로}}를 한 번 받는다."""
    import torch
    import tcn
    torch.set_num_threads(1)
    _CW.update(floor=floor, te=te, x=x, fold=fold, meta=meta or {},
               pd={sd: {int(t): float(v) for t, v in zip(te, p) if np.isfinite(v)} for sd, p in (P or {}).items()},
               fm={sd: FoldModel({f: tcn.load(pth)[0] for f, pth in fs.items()}) for sd, fs in (MP or {}).items()})


def _core_job(a):
    """(모드, 시드, 운용점 또는 None = Metop-C 배포 운용점) → (경보 시작, 마지막 경보 tick), 탑재 Python 코어."""
    from onboard_detector import classifier as clm
    mode, sd, op = a
    W = _CW
    if mode == "ai":
        tb = core_tables("always_on_classifier", W["floor"], op)
        return episodes_of(core_alert(tb, W["te"], W["x"], clm.StoredClassifier(W["pd"][sd], tb.tau)))
    tb = core_tables("gated", W["floor"], op)
    return episodes_of(core_alert(tb, W["te"], W["x"], clm.from_tables(W["fm"][sd], tb, W["meta"][sd]), W["fold"]))


def core_pool(workers, floor, te, x, P=None, MP=None, meta=None, fold=None):
    return get_context("spawn").Pool(workers, initializer=_core_init, initargs=(floor, te, x, P, MP, meta, fold))


def core_runs(workers, floor, te, x, P, MP, meta, fold, jobs):
    """jobs = [(모드, 시드, 운용점 또는 None)] → 같은 순서의 (경보 시작, 끝) — 탑재 Python 코어, 자료 처음부터 끝까지."""
    with core_pool(workers, floor, te, x, P, MP, meta, fold) as pool:
        return pool.map(_core_job, jobs, chunksize=1)


def check_span(name, d, work):
    """core_span(라벨 기간 앞 CORE_WARM 부터)으로 돌린 코어 경보가 자료 전체로 돌린 것과 라벨 기간 안에서 같은지(Metop-C 운용점·배포 모델 시드 0)."""
    import tcn
    import torch
    from onboard_detector import classifier as clm
    te, x, floor = d["te"].astype(np.int64), d["x"].astype(float), float(d["floor"])
    start, end = label_period(name, d)
    sl = core_span(te, start, end)
    lo, hi = ms(start), ms(end + pd.Timedelta(days=1))
    z, _ = zseries(d, work)
    ends = np.flatnonzero(np.convolve(np.isfinite(z).astype(np.int64), np.ones(40, np.int64), mode="valid") == 40) + 39
    X = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 40)[ends - 39], dtype=np.float32)[:, None, :]
    net, meta = tcn.load(DEPLOY / "seed0" / "deploy.pt")
    p = np.full(len(te), np.nan)
    with torch.inference_mode():
        for i in range(0, len(X), 8192):
            p[ends[i:i + 8192]] = torch.softmax(net(torch.as_tensor(X[i:i + 8192])), dim=1)[:, 1].numpy()
    r = dict(sensor=name, warm_days=CORE_WARM // DAY)
    for mode in ("ai", "gated"):
        out = []
        for tt, xx, pp in ((te, x, p), (te[sl], x[sl], p[sl])):
            if mode == "ai":
                tb = core_tables("always_on_classifier", floor)
                clf = clm.StoredClassifier({int(t): float(v) for t, v in zip(tt, pp) if np.isfinite(v)}, tb.tau)
            else:
                tb = core_tables("gated", floor)                  # 전체 = TorchModel 그대로, 범위 = FoldModel(같은 입력 다시 안 씀)도 함께 확인
                clf = clm.from_tables(tcn.TorchModel(net) if tt is te else FoldModel({-1: net}), tb, meta)
            s_, e_ = episodes_of(core_alert(tb, tt, xx, clf))
            k = (tt[s_] > lo) & (tt[s_] <= hi)
            out.append((tt[s_][k], tt[e_][k]))
        r[f"{mode}_n_full"], r[f"{mode}_n_span"] = len(out[0][0]), len(out[1][0])
        r[f"{mode}_same"] = int(len(out[0][0]) == len(out[1][0]) and np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1]))
    print("check_span", r, flush=True)
    return r


def check_core(name, d, work):
    """Python 코어 대 C 코어(RC mode 2, Metop 배포 가중치 그대로): Rule-gated 경보 시작이 같은지."""
    import tcn
    from onboard_detector import classifier as clm
    te, x, floor = d["te"].astype(np.int64), d["x"].astype(float), float(d["floor"])
    RC.WORK = Path(work)
    cfg = RC.WORK / "chk2.bin"
    RC.table(cfg, 2, floor=floor, **GAP_V4, freeze_max=FREEZE_V4)
    sc, _ = RC.episodes(RC.core("chk2", cfg, te, x)["state"])
    tb = core_tables("gated", floor)
    net, meta = tcn.load(BUNDLE / "gated" / "deploy.pt")
    sp, _ = episodes_of(core_alert(tb, te, x, clm.from_tables(tcn.TorchModel(net), tb, meta)))
    r = dict(sensor=name, n_c=len(sc), n_py=len(sp), same=int(len(sc) == len(sp) and np.array_equal(np.asarray(sc), sp)))
    print("check", r, flush=True)
    return r


def rule_dev(name, d, refs, start, end, work, out, tag, workers):
    """Rule: 운용점은 Metop 개발 선택 엔진·격자·절차 그대로(rule_engine_select = kofn_rule, 라벨 기간 전체에서 — Rule 은 학습이 없어
    Metop 개발 선택도 자료 전체로 고름), 채점은 고른 운용점을 보드와 같은 C 코어(svc_host, 최소 여유 D 0 = Metop 격자)로 자료 처음부터 끝까지.
    작은 사건(세기 아래 1/3)을 운용점 채점에서 뺀 줄도(채점은 모든 사건). Metop-C 운용점 그대로도 한 줄. 엔진 대 코어 경보 시작 대조를 함께 적음."""
    te, x, floor = d["te"].astype(np.int64), d["x"].astype(float), float(d["floor"])
    wins = [(ms(start), ms(end + pd.Timedelta(days=1)))]
    rows, alerts, grids = [], [], []

    def core(c, i):
        job = (str(work), f"r{tag[:3]}{i}", floor, te, x, float(c["k"]), 0.0, int(c["T"]) // 15, float(c["q"]), int(c["Te"]) // 15, float(c["qe"]))
        return _rule_job(job)

    def keep(model, c, st, **extra):
        rows.append(dict(sensor=name, block="dev", model=model, train="all (in-sample)" if "tuned" in model else "none", D=0.0,
                         **{k: c[k] for k in ("k", "T", "q", "Te", "qe")}, **extra, **score_wins(te, st, refs, wins)))
        alerts.extend(dict(model=model, start_ms=int(te[a])) for a in st)
        print(rows[-1], flush=True)

    c0 = metop_ops()["rule"]                                       # Metop 배포 Rule(results/operating_points.json)
    keep("Rule as Metop-C", c0, core(c0, 0))
    sm = small_events(refs, te, x, start, end)[0]
    es = slice(None)                                               # v4 엔진은 자료 처음부터 끝까지(코어와 tick 마다 같음)
    _, o = zseries(d, work)                                        # v4 C 코어 배경(Rule 표와 같음)
    for i, (model, drop) in enumerate((("Rule tuned (Metop grid, D 0)", None),
                                       ("Rule tuned (Metop grid, D 0, no small)", refs.onset_ms.to_numpy(np.int64)[sm])), 1):
        op, g = select_rule_grid(workers, te[es], x[es], o["m"][es], o["s"][es], floor, refs, wins, drop)   # 세 방식 공통 격자
        grids.append(g.assign(small_out=drop is not None))
        st = core(op, i)
        eng = rule_engine_episodes(x[es], o["m"][es], o["s"][es], floor, op)[0]
        keep(model, op, st, **{f"engine_core_{k}": v for k, v in same_starts(te[es], eng, te, st, wins).items()})
    pd.concat(grids, ignore_index=True).to_csv(out / f"rule_grid_{tag}.csv", index=False, lineterminator="\n")
    pd.DataFrame(alerts).to_csv(out / f"rule_alerts_{tag}.csv", index=False, lineterminator="\n")
    return rows


def asis_rows(name, d, refs, start, end, work, seeds=(0, 1, 2)):
    """라벨 없이 Metop-C 그대로: 상시 TCN·Rule-gated 를 Metop 배포 모델(시드 0–2)과 배포 표(floor 만 자료별)로 탑재 Python 코어에서,
    라벨 기간 전체를 dev_oof 와 같은 채점으로(표 6 의 '라벨 없음' 행)."""
    import tcn
    import torch
    from onboard_detector import classifier as clm
    te, x, floor = d["te"].astype(np.int64), d["x"].astype(float), float(d["floor"])
    wins = [(ms(start), ms(end + pd.Timedelta(days=1)))]
    z, _ = zseries(d, work)
    ends = np.flatnonzero(np.convolve(np.isfinite(z).astype(np.int64), np.ones(40, np.int64), mode="valid") == 40) + 39
    X = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 40)[ends - 39], dtype=np.float32)[:, None, :]
    rows = []
    for seed in seeds:
        base, meta = tcn.load(DEPLOY / f"seed{seed}" / "deploy.pt")
        p = np.full(len(te), np.nan)
        base.eval()
        with torch.inference_mode():
            for i in range(0, len(X), 8192):
                p[ends[i:i + 8192]] = torch.softmax(base(torch.as_tensor(X[i:i + 8192])), dim=1)[:, 1].numpy()
        tb = core_tables("always_on_classifier", floor)
        st = episodes_of(core_alert(tb, te, x, clm.StoredClassifier({int(t): float(v) for t, v in zip(te, p) if np.isfinite(v)}, tb.tau)))[0]
        rows.append(dict(sensor=name, block="dev", model="TCN as Metop-C", train="none", seed=seed, **score_wins(te, st, refs, wins)))
        tb = core_tables("gated", floor)
        st = episodes_of(core_alert(tb, te, x, clm.from_tables(tcn.TorchModel(base), tb, meta)))[0]
        rows.append(dict(sensor=name, block="dev", model="Gated as Metop-C", train="none", seed=seed, **score_wins(te, st, refs, wins)))
        print(rows[-2:], flush=True)
    return rows


def _ckpt_dir(c):
    """--ckpt 로 받은 폴더 문자열. Git Bash 가 쉼표 목록의 첫 경로만 D:/ 로 바꿔 넘겨 나머지가 /d/... 로 남은 manifest 가 있다 → Windows 경로로."""
    if os.name == "nt" and len(c) > 2 and c[0] == "/" and c[2] == "/" and c[1].isalpha():
        c = c[1].upper() + ":" + c[2:]
    return Path(c)


def oof_scores(d, work, ckdir, tag, seed=0, msfx=""):
    """ckdir = dev_oof 결과 폴더. 그 폴더의 manifest_<tag><msfx>.json(가중치 폴더 ckpt_from, 쉼표 목록 가능)·blocks_<tag>.csv 와 접기 가중치로
    상시 TCN OOF 점수를 다시 만든다(사건 그림용, dev_oof 의 점수와 같은 식). --modes ai 실행은 manifest 이름에 _ai 꼬리(msfx)가 붙고 ckpt_from 이
    폴더 여럿일 수 있다 — dev_oof 처럼 ckpt_from 을 차례로 보고 없으면 ckdir 의 가중치(같은 코드로 다시 학습한 것)."""
    import folds as FD
    import tcn
    import torch
    te = d["te"].astype(np.int64)
    z, _ = zseries(d, work)
    ends = np.flatnonzero(np.convolve(np.isfinite(z).astype(np.int64), np.ones(40, np.int64), mode="valid") == 40) + 39
    X = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 40)[ends - 39], dtype=np.float32)[:, None, :]
    man = json.loads((Path(ckdir) / f"manifest_{tag}{msfx}.json").read_text(encoding="utf-8"))
    blocks = pd.read_csv(Path(ckdir) / f"blocks_{tag}.csv")
    dirs = [_ckpt_dir(c) for c in (man.get("ckpt_from") or "").split(",") if c] + [Path(ckdir)]   # --ckpt 로 다시 쓴 가중치는 처음 학습한 폴더에 있음
    fb = blocks.fold.to_numpy()
    b = FD.block_of(te, blocks)
    tf = np.where(b >= 0, fb[np.maximum(b, 0)], -1)
    p = np.full(len(te), np.nan)
    for f in sorted(set(fb[fb >= 0])):
        fn = f"ft_{tag}_s{seed}_f{f}.pt"
        model, km = tcn.load(next(c / fn for c in dirs if (c / fn).exists()))
        assert km.get("seed") == seed and km.get("fold") == f
        pf = np.full(len(te), np.nan)
        model.eval()
        with torch.inference_mode():
            for i in range(0, len(X), 8192):
                pf[ends[i:i + 8192]] = torch.softmax(model(torch.as_tensor(X[i:i + 8192])), dim=1)[:, 1].numpy()
        p[tf == f] = pf[tf == f]
    return p


RAMP_YEAR_K = (1, 3, 5, 10, None)                                  # None = 그 해 사건 전부


def ramp_year(name, d, refs, start, end, work, out, tag, workers, seeds=(0, 1, 2), ckpt=None, years=None, kset=RAMP_YEAR_K, modes=("ai", "gated"),
              asis_ops=None):
    """부분 튜닝 — 라벨 사건이 가장 많은 해 하나에서 시간순 앞의 k 개 사건(사건마다 onset − 10 일 ~ end + 10 일, 그 해 안으로 자름)만으로
    Rule 운용점(Metop 격자 D 0, rule_dev 와 같은 절차), TCN 파인튜닝(Metop 배포 모델에서)과 운용점(select_dev, 개발 OOF 와 같은 격자·절차)을 고르고,
    채점은 그 해를 뺀 라벨 기간 전체(과거·미래, 튜닝 자료와 겹치지 않음)를 같은 코어로(Rule = svc_host, TCN = onboard_detector).
    k = 0 기준: Rule 레시피·Rule Metop-C 그대로·TCN 과 Rule-gated Metop 가중치·운용점 그대로.
    years = 튜닝 해 묶음 목록(다른 해·두 해로도), 예 [(2023,), (2023, 2024)] — 묶음마다 그 해들의 사건으로 고르고 그 해들을 뺀
    라벨 기간으로 채점. None = 사건이 가장 많은 해 하나. Rule 진입 격자 경보와 k = 0 경보는 묶음과 무관해 한 번만 돌림."""
    import kofn_rule as KR
    import tcn
    import torch
    from onboard_detector import classifier as clm
    te, x, floor = d["te"].astype(np.int64), d["x"].astype(float), float(d["floor"])
    beg, fin = ms(start), ms(end + pd.Timedelta(days=1))
    lab = refs[(refs.onset_ms > beg) & (refs.onset_ms <= fin)].sort_values("onset_ms").reset_index(drop=True)
    cnt = pd.to_datetime(lab.onset_ms, unit="ms").dt.year.value_counts()
    ysets = [tuple(sorted(int(v) for v in y)) for y in years] if years else [(int(cnt[cnt == cnt.max()].index.min()),)]   # 같으면 이른 해

    def setup(ys):
        """튜닝 구간(이어진 해는 하나로), 시험 구간(라벨 기간에서 튜닝 구간을 뺀 것), 튜닝 해의 사건."""
        iv = []
        for yy in ys:
            lo, hi = max(beg, ms(f"{yy}-01-01")), min(fin, ms(f"{yy + 1}-01-01"))
            if iv and lo <= iv[-1][1]:
                iv[-1][1] = max(iv[-1][1], hi)
            else:
                iv.append([lo, hi])
        test, a = [], beg
        for lo, hi in iv:
            if lo > a:
                test.append((a, lo))
            a = max(a, hi)
        if fin > a:
            test.append((a, fin))
        inside = np.zeros(len(lab), bool)
        for lo, hi in iv:
            inside |= ((lab.onset_ms > lo) & (lab.onset_ms <= hi)).to_numpy()
        return iv, test, lab[inside].reset_index(drop=True)

    def tune_wins(ev, iv, k):
        w = []
        for a, b in zip(ev.onset_ms[:k], ev.end_ms[:k]):
            lo, hi = next((lo, hi) for lo, hi in iv if lo < a <= hi)
            w.append((max(lo, int(a) - RAMP_PAD), min(hi, int(b) + RAMP_PAD)))
        w.sort()
        mg = [list(w[0])]
        for a, b in w[1:]:
            if a <= mg[-1][1]:
                mg[-1][1] = max(mg[-1][1], b)
            else:
                mg.append([a, b])
        return [tuple(m) for m in mg]

    rows, infos = [], []
    # Rule: 운용점은 kofn_rule 엔진(rule_engine_select, 튜닝 창에서 — 엔진 경보는 k·해 묶음이 같이 씀), 채점은 C 코어(D 0, 자료 처음부터 끝까지)
    core_rule = lambda c, i: _rule_job((str(work), f"y{tag[:3]}{i}", floor, te, x, float(c["k"]), float(c.get("D", 0.0)), int(c["T"]) // 15,
                                        float(c["q"]), int(c["Te"]) // 15, float(c["qe"])))
    tcn_modes = tuple(m for m in modes if m != "rule")             # rule = Rule 행만(레시피 + D 격자 튜닝), TCN 계산 없음
    c0 = metop_ops()["rule"]                                       # Metop 배포 Rule(results/operating_points.json)
    st_c0 = core_rule(c0, 0)
    rc = recipe_of(d, orbit=next((s[1] for s in U.SETS if s[0] == name), None))
    st_rc = run_rule(d, rc["k"], rc["D"], rc["n"], rc["q"], rc["ne"], rc["qe"], f"yrcp{tag[:3]}", work)
    rc_old = recipe_of(d, fixed=True)
    st_rc_old = run_rule(d, rc_old["k"], rc_old["D"], rc_old["n"], rc_old["q"], rc_old["ne"], rc_old["qe"], f"yrco{tag[:3]}", work)
    # TCN·Rule-gated
    z, o = zseries(d, work)
    ok = np.isfinite(z).astype(np.int64)
    ends = np.flatnonzero(np.convolve(ok, np.ones(40, np.int64), mode="valid") == 40) + 39
    X = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 40)[ends - 39], dtype=np.float32)[:, None, :]
    y = np.zeros(len(te), np.int8)
    for a, b in zip(refs.onset_ms, refs.end_ms):
        y[(te >= a) & (te <= b)] = 1
    yw, t_end, t_beg = y[ends], te[ends], te[ends - 39]

    def proba(model):
        p = np.full(len(te), np.nan)
        model.eval()
        with torch.inference_mode():
            for i in range(0, len(X), 8192):
                p[ends[i:i + 8192]] = torch.softmax(model(torch.as_tensor(X[i:i + 8192])), dim=1)[:, 1].numpy()
        return p

    # TCN·Rule-gated 의 운용점은 Metop 평가 엔진(kofn_tcn, opselect 의 gated 엔진)으로 고르고, 채점은 탑재 Python 코어로 자료 처음부터 끝까지
    sl = slice(None)
    te_s, x_s = te[sl], x[sl]
    m_z, s_z = o["m"], o["s"]                                         # TCN 입력 z 의 배경(학습과 같은 C 코어 배경)
    es = slice(None)                                                   # v4 엔진: Rule·상시 TCN 은 자료 처음부터 끝까지
    EA = (te[es], x[es], m_z[es], s_z[es], floor)
    gs = core_span(te, start, end)                                     # Rule-gated 엔진은 라벨 기간 앞 30 일부터(dev_oof 와 같은 까닭)
    GA = (te[gs], x[gs], m_z[gs], s_z[gs], floor)
    ckdirs = [Path(c) for c in (ckpt.split(",") if ckpt else [])] + [out]   # 쉼표로 여러 폴더(처음 학습한 폴더들)
    BM = {seed: tcn.load(DEPLOY / f"seed{seed}" / "deploy.pt") for seed in seeds}
    meta0 = {seed: BM[seed][1] for seed in seeds}
    if tcn_modes:
        res0 = core_runs(workers, floor, te_s, x_s, {sd: proba(BM[sd][0])[sl] for sd in seeds}, {sd: {-1: DEPLOY / f"seed{sd}" / "deploy.pt"} for sd in seeds},
                         meta0, None, [(mode, sd, (asis_ops or {}).get(mode)) for mode in tcn_modes for sd in seeds])   # --asis-ops 면 그 운용점(배포 표 위에 apply_op)
        asis = {(mode, sd): ep[0] for (mode, sd), ep in zip([(mode, sd) for mode in tcn_modes for sd in seeds], res0)}
    for ys in ysets:
        Y = "+".join(map(str, ys))
        iv, test, ev = setup(ys)
        print(f"{name}: 튜닝 해 {Y}(사건 {len(ev)}), 시험 = 그 해를 뺀 라벨 기간(사건 {len(lab) - len(ev)})", flush=True)

        def add(model, train, st, tt=te, **extra):
            rows.append(dict(sensor=name, block=f"ramp {Y}", model=model, train=train, **extra, **score_wins(tt, st, refs, test)))
            print({k: rows[-1][k] for k in ("model", "train", "tp", "fp", "fn", "f1", "delay_h") if k in rows[-1]}, flush=True)

        ks = [(k, min(k, len(ev)) if k else len(ev)) for k in kset]
        ks = list(dict((n, (k, n)) for k, n in ks).values())         # 그 해 사건 수보다 큰 k 는 '전부'와 같아 뺌
        if "rule" in modes:                                            # 레시피 그대로 + 레시피 격자(공통 격자 + D) 튜닝
            add("Rule recipe", "none", st_rc, recipe=rc["recipe"], k_=rc["k"], D_=rc["D"], T=15 * rc["n"], q=rc["q"], Te=15 * rc["ne"], qe=rc["qe"])
            # 레시피는 NOAA 목록으로 골랐으므로 같은 시험 구간을 NOAA 목록(±24 h)으로도 채점(d["refs"] = uni.load 의 NOAA 목록)
            rows.append(dict(sensor=name, block=f"ramp {Y}", model="Rule recipe", train="none", scoring="NOAA list", recipe=rc["recipe"],
                             **score_wins(te, st_rc, d["refs"], test)))
            print({k: rows[-1][k] for k in ("model", "scoring", "tp", "fp", "fn", "f1", "delay_h")}, flush=True)
            add("Rule recipe (1202 fixed)", "none", st_rc_old, recipe=rc_old["recipe"], k_=rc_old["k"], D_=rc_old["D"], T=15 * rc_old["n"],
                q=rc_old["q"], Te=15 * rc_old["ne"], qe=rc_old["qe"])
            add("Rule as Metop-C", "none", st_c0)
            for k, n in ks:
                w = tune_wins(ev, iv, n)
                op, g = select_rule_grid(workers, *EA, refs, w, None, grid=dict(GRID, D=RECIPE_D))
                add("Rule tuned (grid + D)", f"{n} events", core_rule(op, 200 + n), k_=op["k"], D_=op["D"], T=op["T"], q=op["q"], Te=op["Te"],
                    qe=op["qe"], tune_f1=float(g.f1.max()))
        elif "ai" in modes:                                            # Rule 은 빠른 쪽(ai) 실행에 함께
            add("Rule recipe", "none", st_rc, recipe=rc["recipe"])
            add("Rule as Metop-C", "none", st_c0)
            for k, n in ks:
                w = tune_wins(ev, iv, n)
                op, g = select_rule_grid(workers, *EA, refs, w, None)          # 세 방식 공통 격자
                add("Rule tuned (Metop grid, D 0)", f"{n} events", core_rule(op, 100 + n), k_=op["k"], T=op["T"], q=op["q"], Te=op["Te"], qe=op["qe"],
                    tune_f1=float(g.f1.max()))
        for seed in seeds:
            for mode in tcn_modes:
                add("TCN as Metop-C" if mode == "ai" else "Gated as Metop-C", "none", asis[mode, seed], tt=te_s, seed=seed)
        for k, n in (ks if tcn_modes else []):
            w = tune_wins(ev, iv, n)
            m = np.zeros(len(ends), bool)
            for lo, hi in w:
                m |= (t_beg > lo) & (t_end <= hi)
            MP, P = {}, {}
            for seed in seeds:
                base, meta = BM[seed]
                fn = f"ft_{tag}_y{Y}k{n}_s{seed}.pt"
                path = next((c / fn for c in ckdirs if (c / fn).exists()), out / fn)
                if path.exists():
                    mdl, km = tcn.load(path)
                    assert km.get("seed") == seed and km.get("n_events") == n and km.get("n_train") == int(m.sum()), (path, km.get("n_train"), int(m.sum()))
                else:
                    try:
                        mdl = tcn.finetune(base, X[m], yw[m], int(meta.get("epochs", 13)), seed)
                    except tcn.NoPositiveError:
                        rows.append(dict(sensor=name, block=f"ramp {Y}", model="TCN fine-tuned", train=f"{n} events", seed=seed,
                                         note="no complete 40-tick window inside the labelled events"))
                        continue
                    tcn.save(mdl, path, {**meta, "seed": seed, "year": ys[0] if len(ys) == 1 else list(ys), "n_events": n, "n_train": int(m.sum())})
                MP[seed], P[seed] = {-1: path}, proba(mdl)[sl]
            if not P:
                continue
            sd = sorted(P)
            for mode in tcn_modes:
                if mode == "ai":                                           # 세 방식 공통 격자
                    op, _ = select_ai_grid(workers, {s: P[s][es] for s in sd}, te[es], x[es], refs, w)
                else:
                    op, g_ = select_gated_grid(workers, sd, *GA, {s: P[s][gs] for s in sd}, MP, None, refs, w,
                                               grid=dict(GRID, D=GATED_D) if GATED_D else GRID)   # 게이트 D 격자
                    g_.to_csv(out / f"ramp_grid_{tag}_gated_y{Y}k{n}.csv", index=False, lineterminator="\n")   # 튜닝 격자표(고르는 규칙과 상관없이 같음)
                print(f"  {n} events: op {mode} {op}", flush=True)
                res = core_runs(workers, floor, te_s, x_s, P, MP, meta0, None, [(mode, s, op) for s in sd])
                for i, seed in enumerate(sd):
                    add("TCN fine-tuned" if mode == "ai" else "Gated fine-tuned", f"{n} events", res[i][0], tt=te_s, seed=seed,
                        **{f"sel_op_{mode}": json.dumps(op)})
        infos.append(dict(year=Y, n_year=len(ev), n_test=len(lab) - len(ev),
                          test=[[str(pd.Timestamp(a, unit="ms")), str(pd.Timestamp(b, unit="ms"))] for a, b in test], k=[n for _, n in ks]))
    return rows, (infos if years else infos[0])


def dev_oof(name, d, refs, start, end, work, out, tag, seeds=(0, 1, 2), ckpt=None, small=False, workers=7, train_only=False, modes=("ai", "gated")):
    """개발 OOF(Metop 개발과 같은 방법): 사건 ±10 일 달력 블록 5-fold 로 Metop 배포 모델에서 파인튜닝, OOF 점수에서 운용점 하나, 전체 학습은 상한 참고.
    운용점은 Metop 평가 엔진(select_dev "ai" = kofn_tcn, gated_engine_select)으로 고르고 탑재 코어로 자료 처음부터
    끝까지 채점, fold 는 사건 크기가 골고루(folds.assign_folds_by_size — Metop 은 fold 마다 크기별 사건 5개 이상, 이 검출기들은 사건이 적어
    그것을 보장할 수 없어 크기 균형으로), small = 작은 사건(세기 아래 1/3)을 학습과 운용점 채점에서 뺌(채점은 모든 사건)."""
    import folds as FD
    import tcn
    import torch
    te, x, floor = d["te"].astype(np.int64), d["x"].astype(float), float(d["floor"])
    z, o = zseries(d, work)
    ok = np.isfinite(z).astype(np.int64)
    ends = np.flatnonzero(np.convolve(ok, np.ones(40, np.int64), mode="valid") == 40) + 39
    X = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, 40)[ends - 39], dtype=np.float32)[:, None, :]
    y = np.zeros(len(te), np.int8)
    for a, b in zip(refs.onset_ms, refs.end_ms):
        y[(te >= a) & (te <= b)] = 1
    yw, t_end = y[ends], te[ends]
    beg, fin = ms(start), ms(end + pd.Timedelta(days=1))
    lab = refs[(refs.onset_ms > beg) & (refs.onset_ms <= fin)]
    sm, inten, edge = small_events(refs, te, x, start, end)
    blocks = FD.calendar_blocks(list(zip(lab.onset_ms, lab.end_ms)), beg, fin, BIN)
    wb = FD.block_of(t_end, blocks)
    eb = FD.block_of(refs.onset_ms.to_numpy(np.int64), blocks)         # 사건의 블록(-1 = 라벨 기간 밖)
    bsize = np.full(len(blocks), np.nan)
    for b_, v in zip(eb, inten):
        if b_ >= 0 and np.isfinite(v):
            bsize[b_] = v if np.isnan(bsize[b_]) else max(bsize[b_], v)
    blocks = FD.assign_folds_by_size(blocks, bsize, DEV_K)
    fb = blocks.fold.to_numpy()
    wf = np.where(wb >= 0, fb[np.maximum(wb, 0)], -1)
    tb_ = FD.block_of(te, blocks)
    tf = np.where(tb_ >= 0, fb[np.maximum(tb_, 0)], -1)                # tick 의 접기(-1 = 라벨 기간 밖)
    fsum = FD.fold_summary(blocks, list(zip(lab.onset_ms, lab.end_ms)), wb[wb >= 0], yw[wb >= 0])
    q1, q2 = np.nanquantile(inten[eb >= 0], [1 / 3, 2 / 3])           # 사건 세기 3분위(아래 1/3 = 작은 사건)
    cls, ef = np.digitize(inten, [q1, q2]), np.where(eb >= 0, fb[np.maximum(eb, 0)], -1)
    for j, nm in enumerate(("n_small", "n_mid", "n_large")):
        fsum[nm] = [int(((ef == f) & (cls == j) & np.isfinite(inten)).sum()) for f in fsum.fold]
    fsum["max_intensity"] = [float(np.nanmax(inten[ef == f])) if (ef == f).any() else np.nan for f in fsum.fold]
    print(fsum.to_string(index=False), flush=True)
    in_small = np.zeros(len(ends), bool)                               # 마지막 tick 이 작은 사건 안인 창(train_full --small 과 같음)
    for a, b in zip(refs.onset_ms[sm], refs.end_ms[sm]):
        in_small |= (t_end >= a) & (t_end <= b)
    drop = refs.onset_ms.to_numpy(np.int64)[sm] if small else None
    sfx = "_ns" if small else ""
    wins = [(beg, fin)]
    sl = slice(None)                                                   # 코어·엔진 모두 자료 처음부터 끝까지(채점은 라벨 기간)
    te_s, x_s, tf_s = te[sl], x[sl], tf[sl]
    rows, alerts, ops = [], [], []

    def proba(model):
        p = np.full(len(te), np.nan)
        model.eval()
        with torch.inference_mode():
            for i in range(0, len(X), 8192):
                p[ends[i:i + 8192]] = torch.softmax(model(torch.as_tensor(X[i:i + 8192])), dim=1)[:, 1].numpy()
        return p

    def keep(model, train, op_name, seed, ep):
        s_, e_ = (np.asarray(v, int) for v in ep)                     # tick 번호
        alerts.extend(dict(model=model, train=train, op=op_name, seed=seed, start_ms=int(te_s[a]), end_ms=int(te_s[b])) for a, b in zip(s_, e_))
        rows.append(dict(sensor=name, block="dev OOF", model=model, train=train, op=op_name, seed=seed, **score_wins(te_s, s_, refs, wins)))
        print(rows[-1], flush=True)

    # 1. 학습(시드마다 접기 5개 + 전체 하나), 점수. OOF 점수 = tick 마다 그 tick 을 학습에 안 쓴 접기 모델(라벨 기간 밖은 전체 모델)
    MP, P = {}, {}
    for seed in seeds:
        base, meta = tcn.load(DEPLOY / f"seed{seed}" / "deploy.pt")
        epochs = int(meta.get("epochs", 13))
        mods = {}
        for f in list(range(DEV_K)) + ["all"]:
            m = (wf >= 0) if f == "all" else (wf >= 0) & (wf != f) & ~FD.boundary_excluded(t_end, blocks, f, 40, BIN)
            if small:
                m &= ~in_small
            fn = f"ft_{tag}{sfx}_s{seed}_{'all' if f == 'all' else f'f{f}'}.pt"
            path = next((Path(c) / fn for c in (ckpt.split(",") if ckpt else []) if (Path(c) / fn).exists()), out / fn)
            if path.exists():                                     # 같은 코드로 학습해 저장한 가중치를 다시 씀(--ckpt, 이어 돌리기)
                mods[f], km = tcn.load(path)
                assert km.get("seed") == seed and km.get("fold") == f and km.get("n_train") == int(m.sum()), (path, km.get("n_train"), int(m.sum()))
            else:
                mods[f] = tcn.finetune(base, X[m], yw[m], epochs, seed)
                tcn.save(mods[f], path, {**meta, "fold": f, "seed": seed, "epochs": epochs, "n_train": int(m.sum()), "small_out": bool(small)})
            MP.setdefault(seed, {})[-1 if f == "all" else f] = path
        pa = proba(mods["all"])
        p = pa.copy()
        for f in range(DEV_K):
            pf = proba(mods[f])
            p[tf == f] = pf[tf == f]
        P[seed, "oof"], P[seed, "all"] = p[sl], pa[sl]
        print(f"  seed {seed} trained", flush=True)
    if train_only:                                                     # --train-only: 가중치만 만들고 끝
        return None, fsum
    meta0 = {sd: tcn.load(DEPLOY / f"seed{sd}" / "deploy.pt")[1] for sd in seeds}
    # 2. 운용점: Metop 평가 엔진으로 고르고(상시 TCN = kofn_tcn, Rule-gated = opselect 의 gated 엔진), 탑재 코어로 자료 처음부터 끝까지 채점.
    #    OOF 점수로 한 번 고른 것, 전체 학습 점수로 한 번 고른 것(상한), Metop-C 운용점 그대로. 엔진 대 코어 경보 시작 대조를 ops 에 적음.
    m_z, s_z = o["m"], o["s"]                                         # TCN 입력 z 의 배경(학습에 쓴 것과 같은 C 코어 배경)
    # 엔진 범위: 상시 TCN 은 자료 처음부터 끝까지(빠름). Rule-gated 는 라벨 기간 앞 30 일부터(core_span) — 라벨 기간 판정은 자료 전체와 같고
    # (v4 엔진 = 코어, 코어는 check_span 으로 확인) 계산은 약 3 분의 1. 채점(core_runs)은 둘 다 자료 처음부터 끝까지.
    spans = {"ai": slice(None), "gated": core_span(te, start, end)}
    msfx = "" if set(modes) == {"ai", "gated"} else "_" + "_".join(modes)
    for src in (("oof",) if small else ("oof", "all")):                # 작은 사건 빼기는 OOF 만(전체 학습 상한은 모든 사건 판에서)
        train, op_name = (f"{DEV_K}-fold", "dev-selected") if src == "oof" else ("all (in-sample)", "in-sample selected")
        PS = {sd: P[sd, src] for sd in seeds}
        MS = {sd: (MP[sd] if src == "oof" else {-1: MP[sd][-1]}) for sd in seeds}
        fs = tf_s if src == "oof" else None
        for mode in modes:
            es = spans[mode]
            PE, fe = {sd: PS[sd][es] for sd in seeds}, (fs[es] if fs is not None else None)
            EA = (te[es], x[es], m_z[es], s_z[es], floor)
            if mode == "ai":                                           # 세 방식 공통 격자
                op, g = select_ai_grid(workers, PE, te[es], x[es], refs, wins, drop)
            else:
                op, g = select_gated_grid(workers, seeds, *EA, PE, MS, fe, refs, wins, drop)
            jobs = [(mode, sd, op) for sd in seeds] + ([(mode, sd, None) for sd in seeds] if src == "oof" else [])
            res = core_runs(workers, floor, te_s, x_s, PS, MS, meta0, fs, jobs)
            core_st = {}
            for (_, sd, op_), ep in zip(jobs, res):
                keep("TCN fine-tuned" if mode == "ai" else "Gated fine-tuned", train, op_name if op_ is not None else "Metop-C", sd, ep)
                if op_ is not None:
                    core_st[sd] = ep[0]
            g.to_csv(out / f"opgrid_{tag}{sfx}_{mode}_{src}.csv", index=False, lineterminator="\n")
            chk = [same_starts(te[es], ai_engine_starts(PE[sd], op, x[es]) if mode == "ai" else gated_engine_starts(sd, op["kg"], op, *EA, PE, MS, fe),
                               te_s, core_st[sd], wins) for sd in seeds]
            ops.append(dict(sensor=name, mode=mode, scores=src, **op, sel_f1=float(g.f1.max()),
                            **{f"engine_core_{k}": int(sum(c[k] for c in chk)) for k in ("n_engine", "n_core", "n_same")}))
            print("  op", ops[-1], flush=True)
            pd.DataFrame(rows).to_csv(out / f"metrics_{tag}{sfx}{msfx}.csv", index=False, lineterminator="\n")   # 빨리 끝나는 것부터 쓸 수 있게 중간 저장
            pd.DataFrame(ops).to_csv(out / f"ops_{tag}{sfx}{msfx}.csv", index=False, lineterminator="\n")
    blocks.assign(size=bsize).to_csv(out / f"blocks_{tag}{sfx}.csv", index=False, lineterminator="\n")
    pd.DataFrame(alerts).to_csv(out / f"alerts_{tag}{sfx}{msfx}.csv", index=False, lineterminator="\n")
    pd.DataFrame(ops).to_csv(out / f"ops_{tag}{sfx}{msfx}.csv", index=False, lineterminator="\n")
    return rows, fsum


# ---------------------------------------------------------------- 본체
def write_summary(M, out, title):
    """metrics 행 → summary.md (TCN 은 시드 평균). 계산할 수 없던 칸은 비고에 까닭."""
    keys = ["sensor", "block", "model", "train"]
    cols = ["n_events", "tp", "fp", "fn", "f1", "pod", "far", "delay_h", "realert", "f1_re"]
    M = M.copy()
    for c in cols:
        if c not in M:
            M[c] = np.nan
    S = M.groupby(keys, sort=False)[cols].mean().reset_index()
    notes = (M.dropna(subset=["note"]).groupby(keys, sort=False)["note"].first() if "note" in M else pd.Series(dtype=str))
    S["_m"] = S.model.map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    S["_k"] = S.train.str.extract(r"^(\d+) events")[0].astype(float).fillna(0)
    S = S.sort_values(["sensor", "block", "_m", "_k"], key=lambda c: c.map({"OOF": 0, "ramp": 1}) if c.name == "block" else c, kind="stable")
    f = lambda v: "" if pd.isna(v) else (str(int(v)) if isinstance(v, float) and float(v).is_integer() else (f"{v:.2f}" if isinstance(v, float) else str(v)))
    L = [f"# 다른 검출기 손라벨 채점 ({title})", "",
         "OOF = 연도별 OOF(나머지 해로 고르거나 학습, 그 해 채점, 라벨 기간 전체로 한 번에). ramp = 2019 부터 시간순 앞의 k 개 사건(사건마다 앞뒤 10 일 창)으로 튜닝·학습, 시험 2024-01 ~ 라벨 끝. 라벨을 쓰는 방법은 모두 같은 격자로 고름(Rule 648, TCN 운용점 490).",
         f"손라벨 onset ±24 h 1:1. TCN 은 시드 3개 평균. 매끄러운 레시피 여유 {SMOOTH_D} dex. 작은 사건 = 검출기마다 세기 아래 1/3(원고와 같은 방법, 학습·튜닝에서만 뺌, 채점은 모든 사건).", "",
         "기본 지표는 엄격 채점(원고와 같음, 재경보도 FP). 보조: 재경보 = 첫 경보가 맞은 사건 안(라벨 onset ~ end)의 나중 경보 수, 재경보 뺀 F1(원고 T4(b) 와 같은 정의).", "",
         "| 센서 | 구간 | 모델 | 학습 | 사건 | TP | FP | FN | F1 | POD | FAR | 지연 중앙값 h | 재경보 | 재경보 뺀 F1 | 비고 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        nt = notes.get((r.sensor, r.block, r.model, r.train), "") if r.f1 != r.f1 else ""
        L.append("| " + " | ".join(f(v) for v in (r.sensor, r.block, r.model, r.train, r.n_events, r.tp, r.fp, r.fn, r.f1, r.pod, r.far, r.delay_h,
                                                   r.realert, r.f1_re)) + f" | {nt} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def main():
    global GATED_D
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensors", default=",".join(DEFAULT_SENSORS))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--threads", type=int, default=6, help="torch 스레드(센서를 나눠 병렬로 돌릴 때)")
    ap.add_argument("--no-tcn", action="store_true")
    ap.add_argument("--tcn-from", metavar="DIR", help="TCN 행을 다시 계산하지 않고 DIR 의 metrics_<센서>.csv 에서 그대로 가져옴 "
                    "(TCN 은 BG_MIN_FRAC 과 무관 — Rule 만 바뀐 실행에서 씀)")
    ap.add_argument("--merge", metavar="DIR", help="계산 없이 DIR 의 metrics_*.csv 를 합쳐 summary.md")
    ap.add_argument("--dev-oof", action="store_true", help="개발 OOF(5-fold, Metop-C 운용점, Python 탑재 코어) → <커밋>_dev/")
    ap.add_argument("--ckpt", metavar="DIR", help="--dev-oof: 이 폴더의 ft_<센서>_s<시드>_<접기>.pt 가 있으면 다시 학습하지 않고 씀")
    ap.add_argument("--asis", action="store_true", help="라벨 없이 Metop-C 그대로(상시 TCN·Rule-gated, 탑재 코어, 라벨 기간 전체) → <커밋>_dev/asis_*")
    ap.add_argument("--ramp-year", action="store_true", help="부분 튜닝: 사건이 가장 많은 해의 앞 k 개 사건으로 고르고, 그 해를 뺀 기간으로 채점 → <커밋>_dev/ramp_*")
    ap.add_argument("--ramp-years", metavar="SETS", help="--ramp-year: 튜닝 해 묶음, 쉼표로 묶음·+ 로 해(예 2023,2025,2023+2024). 없으면 사건이 가장 많은 해 하나")
    ap.add_argument("--ramp-k", default="1,3,5,10,all", help="--ramp-year: 사건 수 k, all = 그 해들의 사건 전부, none = 튜닝 없이 '그대로' 행만")
    ap.add_argument("--asis-ops", metavar="FILE", help="--ramp-year: 'as Metop-C' 행의 운용점 파일(operating_points.json 꼴, 키 ai·gated). "
                    "없으면 배포 묶음 그대로. 다른 Metop 운용점으로 표 6 '그대로' 칸을 다시 낼 때 씀")
    ap.add_argument("--pick", choices=["band", "best"], default="best",
                    help="운용점 고르는 규칙(opselect.PICK): best = 개발 F1 1순위(기본), band = 최고 F1 에서 0.005 안 최소 호출. "
                         "band 면 출력 이름 끝에 _pickband, sources.json 에 안 적음. Rule·상시 TCN 격자는 calls 열이 없어 둘이 같음")
    ap.add_argument("--gated-D", default=",".join(map(str, GATED_D)),
                    help="1년 튜닝 Rule-gated 게이트 임계의 최소 여유 D 격자(쉼표, dex). none = D 없음(참고용, 재현 경로에는 쓰지 않음)")
    ap.add_argument("--rule-dev", action="store_true", help="Rule 을 Metop 개발 격자·절차(kofn_rule)로 라벨 기간 전체에서 고름 → <커밋>_dev/rule_*")
    ap.add_argument("--check-core", action="store_true", help="Python 코어 대 C 코어(Rule-gated, Metop 가중치 그대로) 경보 시작 대조")
    ap.add_argument("--check-span", action="store_true", help="코어를 라벨 기간 앞 CORE_WARM 부터 돌린 경보가 자료 전체로 돌린 것과 같은지")
    ap.add_argument("--modes", default="ai,gated", help="--dev-oof·--ramp-year: 운용점을 고를 방법(ai = 상시 TCN·Rule, gated = Rule-gated, "
                    "rule = --ramp-year 에서 Rule 행만: 레시피 그대로 + 공통 격자 + D 튜닝) — 빠른 것부터 따로")
    ap.add_argument("--recipe-json", metavar="FILE", help="레시피 = 16_recipe_common_grid 의 recipe.json(없으면 고정 레시피)")
    ap.add_argument("--train-only", action="store_true", help="--dev-oof: fold·전체 학습 가중치만 만들고 끝(이미 있으면 --ckpt 로 건너뜀)")
    ap.add_argument("--small", action="store_true", help="--dev-oof: 작은 사건(세기 아래 1/3)을 학습과 운용점 채점에서 뺌(채점은 모든 사건), 파일 이름 _ns")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    global RECIPE_JSON
    RECIPE_JSON = str(Path(args.recipe_json).resolve()) if args.recipe_json else None   # 뒤에서 작업 폴더가 바뀌므로 절대 경로로
    if args.merge:
        d = Path(args.merge)
        M = pd.concat([pd.read_csv(p) for p in sorted(d.glob("metrics_*.csv"))], ignore_index=True)
        write_summary(M, d, f"커밋 {d.name}")
        print("summary", d / "summary.md")
        return
    import torch
    torch.set_num_threads(args.threads)
    work = Path(tempfile.mkdtemp(prefix="transfer_hand_"))
    RC.WORK, U.OUT = work, work
    UM.add_sets(all_pods=False)
    rev = subprocess.run(["git", "-C", str(MULTI), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()[:8]
    out = OUT / rev
    out.mkdir(parents=True, exist_ok=True)
    grid = list(itertools.product(*RULE_GRID.values()))
    modes = tuple(m for m in ("rule", "ai", "gated") if m in args.modes.split(","))
    msfx = "" if set(modes) == {"ai", "gated"} else "_" + "_".join(modes)
    import opselect as _OS                                              # 고르는 규칙(_choose 는 부모 프로세스에서 불림)
    _OS.PICK = args.pick
    if args.pick == "band":
        msfx += "_pickband"
    GATED_D = None if args.gated_D == "none" else tuple(float(v) for v in args.gated_D.split(","))
    if GATED_D is None and "gated" in modes and args.ramp_year and args.ramp_k != "none":
        msfx += "_noD"                                                 # D 없는 격자 — 원고 출처 이름과 겹치지 않게
    if args.dev_oof or args.check_core or args.rule_dev or args.ramp_year or args.asis or args.check_span:
        out = OUT / f"{rev}_dev"
        out.mkdir(parents=True, exist_ok=True)
        for name in args.sensors.split(","):
            tag = name.split()[0]
            d = U.load([j for j, s in enumerate(U.SETS) if s[0] == name][0])
            if args.check_span:
                r = check_span(name, d, work)
                pd.DataFrame([r]).to_csv(out / f"check_span_{tag}.csv", index=False, lineterminator="\n")
                assert r["ai_same"] and r["gated_same"], r
                continue
            if args.check_core:
                r = check_core(name, d, work)
                pd.DataFrame([r]).to_csv(out / f"check_core_{tag}.csv", index=False, lineterminator="\n")
                assert r["same"], r
                continue
            refs = committed_labels(LABELS[name][0])
            start, end = label_period(name, d)
            if args.asis:
                pd.DataFrame(asis_rows(name, d, refs, start, end, work)).to_csv(out / f"asis_metrics_{tag}.csv", index=False, lineterminator="\n")
                register("runs", out, tag, "asis")
                print("saved", out, tag, flush=True)
                continue
            if args.ramp_year:
                yrs = [tuple(int(v) for v in s.split("+")) for s in args.ramp_years.split(",")] if args.ramp_years else None
                kset = () if args.ramp_k == "none" else tuple(None if v == "all" else int(v) for v in args.ramp_k.split(","))
                aops = json.loads(Path(args.asis_ops).read_text(encoding="utf-8")) if args.asis_ops else None
                rows, info = ramp_year(name, d, refs, start, end, work, out, tag, args.workers, ckpt=args.ckpt, years=yrs, kset=kset, modes=modes,
                                       asis_ops=aops)
                pd.DataFrame(rows).to_csv(out / f"ramp_metrics_{tag}{msfx}.csv", index=False, lineterminator="\n")
                info = info if isinstance(info, dict) else {"sets": info, "k_arg": args.ramp_k}
                (out / f"ramp_manifest_{tag}{msfx}.json").write_text(json.dumps({"commit": rev, "sensor": name, **info, "grid": GRID, "ckpt_from": args.ckpt,
                                                                           "asis_ops": args.asis_ops, "pick": args.pick,
                                                                           **({"gated_D": GATED_D} if "gated" in modes else {}),
                                                                           **({"recipe_json": args.recipe_json, "recipe_D": RECIPE_D} if "rule" in modes else {})},
                                                                          indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
                if args.asis_ops or args.ramp_k == "none" or msfx.endswith("_noD"):
                    print("시험 실행(--asis-ops·--ramp-k none)이라 sources.json 에 적지 않음", flush=True)   # 원고 출처를 바꾸지 않게(--pick band 는 register 가 막음)
                else:
                    register("runs", out, tag, f"ramp{msfx}")
                print("saved", out, tag, flush=True)
                continue
            if args.rule_dev:
                pd.DataFrame(rule_dev(name, d, refs, start, end, work, out, tag, args.workers)).to_csv(
                    out / f"rule_metrics_{tag}.csv", index=False, lineterminator="\n")
                register("runs", out, tag, "rule_dev")
                print("saved", out, tag, flush=True)
                continue
            rows, fsum = dev_oof(name, d, refs, start, end, work, out, tag, ckpt=args.ckpt, small=args.small, workers=args.workers, train_only=args.train_only,
                                 modes=modes)
            sfx = ("_ns" if args.small else "") + msfx
            if rows is None:
                fsum.to_csv(out / f"folds_{tag}{sfx}.csv", index=False, lineterminator="\n")
                print("trained", out, tag, flush=True)
                continue
            pd.DataFrame(rows).to_csv(out / f"metrics_{tag}{sfx}.csv", index=False, lineterminator="\n")
            fsum.to_csv(out / f"folds_{tag}{sfx}.csv", index=False, lineterminator="\n")
            (out / f"manifest_{tag}{sfx}.json").write_text(json.dumps({
                "commit": rev, "sensor": name, "labels": LABELS[name][0], "label_period": [str(start.date()), str(end.date())],
                "folds": "sem2 folds: 사건 ±10 일 블록 + 21 일 조용한 블록, 사건 크기 뱀 순서(assign_folds_by_size) 5, 경계 40 tick 제외",
                "small_out": bool(args.small), "finetune": "Metop 배포 모델(seed 0–2)에서 전 층, 배포 epoch, 조기종료 없음",
                "core": "onboard_detector(Python), Metop 배포 표 final/{always_on_classifier,gated} 의 floor 만 자료별, 자료 처음부터 끝까지, 채점은 라벨 기간",
                "selection": "세 방식 공통 격자(opselect.GRID, 12-05): Rule select_rule_grid, 상시 TCN select_ai_grid(저장 OOF 점수), Rule-gated select_gated_grid(게이트 시점 배경 고정·연속 지속), 전부 훑기·시드 평균 F1·공통 순서",
                "grid": GRID,
                "floor": float(d["floor"]), "ckpt_from": args.ckpt}, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
            register("runs", out, tag, f"dev{sfx}")
            print("saved", out, tag, flush=True)
        return
    for name in args.sensors.split(","):
        tag = name.split()[0]
        rel = LABELS[name][0]
        i = [j for j, s in enumerate(U.SETS) if s[0] == name][0]
        d = U.load(i)
        te, x = d["te"].astype(np.int64), d["x"].astype(float)
        refs = committed_labels(rel)
        start, end = label_period(name, d)
        years, ramp, ramp_test = windows(refs, start, end)
        small, inten, edge = small_events(refs, te, x, start, end)  # 원고와 같은 방법: 세기 아래 1/3
        drop = refs.onset_ms.to_numpy(np.int64)[small]
        allw = list(years.values())
        rc, ro = recipe_of(d), None
        ro = other_recipe(rc)
        n_in = int(((refs.onset_ms > ms(start)) & (refs.onset_ms <= ms(end + pd.Timedelta(days=1)))).sum())
        print(f"{name}: ticks {len(te):,}, labels {n_in} in {start.date()}–{end.date()} (small {int(small.sum())}), recipe {rc['recipe']} "
              f"(ratio {rc['ratio']:.1f}), ramp k ok {[k for k, w in ramp.items() if w]}", flush=True)
        # Rule 격자: 조합마다 한 번 돌려 모든 창에서 채점
        jobs = [(str(work), f"g{tag[:3]}{j}", float(d["floor"]), te, x, *c) for j, c in enumerate(grid)]
        with get_context("spawn").Pool(args.workers) as pool:
            sts = pool.map(_rule_job, jobs, chunksize=4)
        grid_rows = []
        for j, (c, st) in enumerate(zip(grid, sts)):
            base = dict(sensor=name, combo=j, **dict(zip(RULE_GRID, c)))
            for Y, (lo, hi) in years.items():
                grid_rows.append({**base, "window": f"y{Y}", **score(te, st, refs, lo, hi)})
                grid_rows.append({**base, "window": f"y{Y}_ns", **score(te, st, refs, lo, hi, drop)})
            for k_, w in ramp.items():
                if w is not None:
                    grid_rows.append({**base, "window": f"ramp{k_}", **score_wins(te, st, refs, w)})
            grid_rows.append({**base, "window": "ramp_test", **score(te, st, refs, *ramp_test)})
        G = pd.DataFrame(grid_rows)
        G["dist"] = sum((G[p_] != rc[p_]).astype(int) for p_ in ("k", "D", "n", "q", "ne", "qe"))
        dist = G.groupby("combo")["dist"].first()
        rows = []

        def add(block, model, train, res, **extra):
            rows.append(dict(sensor=name, block=block, model=model, train=train, **extra, **res))

        # A. Rule 연도별 OOF(그리고 작은 사건 빼고 튜닝), 라벨 전체로 고른 값(상한 참고)
        tr_name = f"{len(years)}-fold"
        for suffix, model in (("", "Rule tuned"), ("_ns", "Rule tuned (no small)")):
            got, picks = {}, []
            for Y, (ylo, yhi) in years.items():
                j, _ = pick(G, [f"y{o}{suffix}" for o in years if o != Y], dist)
                picks.append(j)
                got[Y] = in_window(te, sts[j], ylo, yhi) if j is not None else np.array([], int)
            add("OOF", model, tr_name, pooled(te, got, refs, years), picks=" ".join(map(str, picks)))
        j, f1t = pick(G, [f"y{o}" for o in years], dist)
        add("OOF", "Rule tuned (all labels, in-sample)", "all", score_wins(te, sts[j], refs, allw), combo=j, tune_f1=f1t,
            **dict(zip(RULE_GRID, grid[j])))
        # 무라벨 레시피(고른 것·안 고른 것): 두 구간 모두에서
        for model, r_ in (("Rule recipe (selected)", rc), ("Rule recipe (other)", ro)):
            st = run_rule(d, r_["k"], r_["D"], r_["n"], r_["q"], r_["ne"], r_["qe"], f"rcp{r_['recipe']}", work)
            extra = dict(recipe=r_["recipe"], k=r_["k"], D=r_["D"], n=r_["n"], q=r_["q"], ne=r_["ne"], qe=r_["qe"])
            add("OOF", model, "none", score_wins(te, st, refs, allw), **extra)
            add("ramp", model, "none", score_wins(te, st, refs, [ramp_test]), **extra)
        # B. Rule 사건 수 k 개로 튜닝
        for k_, w in ramp.items():
            if w is None:
                rows.append(dict(sensor=name, block="ramp", model="Rule tuned", train=f"{k_} events", note="not enough events before 2024")); continue
            j, f1t = pick(G, [f"ramp{k_}"], dist)
            add("ramp", "Rule tuned", f"{k_} events", score_wins(te, sts[j], refs, [ramp_test]), combo=j, tune_f1=f1t, **dict(zip(RULE_GRID, grid[j])))
        for r_ in rows:
            print(r_, flush=True)
        if args.tcn_from:
            P_ = pd.read_csv(Path(args.tcn_from) / f"metrics_{tag}.csv")
            P_ = P_[P_.model.str.startswith("TCN")]
            assert len(P_) and set(P_.sensor) == {name}, (tag, len(P_))
            rows += [{k_: v_ for k_, v_ in r_.items() if pd.notna(v_)} for r_ in P_.to_dict("records")]
            print(f"  TCN rows: {len(P_)} from {args.tcn_from}", flush=True)
        elif not args.no_tcn:
            rows += tcn_rows(name, d, refs, small, years, ramp, ramp_test, work)
        G.drop(columns="dist").to_csv(out / f"rule_grid_{tag}.csv", index=False, lineterminator="\n")
        pd.DataFrame(rows).to_csv(out / f"metrics_{tag}.csv", index=False, lineterminator="\n")
        (out / f"manifest_{tag}.json").write_text(json.dumps({
            "commit": rev, "sensor": name, "labels": rel, "label_period": [str(start.date()), str(end.date())], "n_labels": n_in,
            "n_small": int(small.sum()), "small": "intensity below the lower tertile of this detector (paper method)", "small_edge": edge,
            "small_vs_note": {"note_small": int(refs.note_small.sum()), "note_small_in_lower_third": int((small & refs.note_small.to_numpy()).sum())}, "years": list(years), "k_events": list(K_EVENTS),
            "ramp_windows": {k: (None if w is None else [[str(pd.Timestamp(a, unit="ms")), str(pd.Timestamp(b, unit="ms"))] for a, b in w])
                             for k, w in ramp.items()},
            "ramp_test_from": str(RAMP_TEST.date()), "recipe": rc, "smooth_recipe_offset_dex": SMOOTH_D, "rule_grid": RULE_GRID, "tcn_window": TCN_W,
            "bg_min_frac": BG_MIN_FRAC, "tcn_rows_from": args.tcn_from},
            indent=1, default=str), encoding="utf-8", newline="\n")
        register("recipe", out, tag, "recipe")
        print("saved", out, tag, flush=True)


if __name__ == "__main__":
    main()
