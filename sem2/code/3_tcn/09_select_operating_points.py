"""Select the three Metop operating points (Rule, always-on TCN, Rule-gated TCN) on the development satellites with the core-v4 evaluation engine.

왜: 탑재 코어 v4(통일 결측 규칙)와 tick 마다 같은 평가 엔진(code/lib/engine_v4.py)으로 운용점을 고른다. 다른 검출기 전이
    (other_detectors/code/1_eval/10_transfer_hand.py)도 이 엔진으로 고르므로 Metop 도 같은 엔진·같은 격자를 쓴다(같은 알고리즘, 같은 격자, 다른 하드웨어).
선택 함수는 다른 검출기 전이와 같은 code/lib/opselect.py 의 것(여기에 새 루프 없음).
  --grid common(기본): 세 방식 공통 격자 opselect.GRID — select_rule_grid / select_ai_grid / select_gated_grid.
  --grid old: 방식마다 따로 둔 격자(참고용으로 남겨 둔 것, 재현 경로에는 쓰지 않는다)
    Rule       rule_engine_select  = kofn_rule 격자(K × TS × QS → 상위 TOP 진입의 TES × QES), 엔진 run_kofn_v4
    상시 TCN   select_dev("ai")    = kofn_tcn 2단계 격자, 엔진 run_ai_v4, 시드 0–2 평균 F1
    Rule-gated gated_engine_select = 게이트 k {0, 0.5, 1} × N 1–6 × M_start 1–6 × M_end 1–6 × τ 쌍, EngineGateV4,
                                     시드 평균 F1 로 시드 공통 한 조합. τ 는 전이와 같은 8개(쌍 36개)
v4 규칙: 배경 m·s = v4 C 코어가 낸 값(배경 이월 1 일, 하루 관측 3/4), 결측 만료 96 tick, Rule-gated 배경 고정 상한 288 tick,
  해제 창 관측 = STALE 아님. TCN 입력 z 도 v4 코어 배경으로 만든다 → OOF 점수는 Metop 접기 모델(fold0–4.pt)로 tick 마다 그 tick 의 fold 모델로 다시 추론
  (fold = 학습 때 oof.parquet 의 fold, 그 OOF 에 줄이 없던 tick 은 앞뒤 fold 가 같을 때 그 fold). Rule-gated 고정 구간 재추론도 같은 fold 모델.
  확인(inputs.json): 저장된 OOF 가 있는 tick 에서 다시 낸 점수가 저장된 점수와 같은 비율(다섯 기·시드 셋 모두 1.0 이어야 한다).
채점: 개발 위성 다섯 기(2013–2018)의 손라벨, onset ±24 h 1:1, 다섯 기를 모은 F1(operating.pool 과 같은 합).
  다섯 기를 한 줄로 잇는다: 위성 사이에 자료 없는 30 일(2,880 tick)을 넣어(결측 만료 96 · 고정 상한 288 · 창 32 · 입력 40 tick 보다 길어)
  한 위성의 상태가 다음 위성으로 넘어가지 않게 하고, 시각은 하루 단위로 밀어 시각 순서를 지킨다. 같은지 확인: check.json 의 concat_equal.
Usage (from sem2/): python code/3_tcn/09_select_operating_points.py [--modes rule,ai,gated] [--workers 8] [--grid common|old] [--publish]
  --time-gated : Rule-gated 작업 하나(시드 0, k 0, N 1)만 돌려 걸린 시간을 재고 끝(전체 = 54 작업).
  --publish    : 세 모드가 같은 실행 폴더에서 다 골라지면 results/operating_points.json 을 쓴다(--grid old 는 이 옵션 없이도 쓴다).
  --publish-from DIR | rule=DIR,ai=DIR,gated=DIR : 다시 고르지 않고 이미 고른 실행 폴더에서 operating_points.json 을 쓴다.
                 뒤 꼴은 방식마다 그 폴더의 grid_<방식>.csv 에서 opselect.PICK 규칙(기본 개발 F1 1순위)으로 다시 골라 쓴다.
  --rule-D     : Rule 공통 격자에 최소 여유 D(RULE_D, 다른 검출기 레시피와 같은 값)를 더해 고름. 임계 10^(m + max(k·s, D)).
                 --modes rule --grid common 과 함께. 출력은 results/select_common_grid_D/<HEAD> 따로(배포 운용점 파일은 건드리지 않음).
                 D 0 줄 = D 없는 공통 격자 Rule 줄.
  --gated-D    : Rule-gated 게이트 임계에도 같은 D(RULE_D). --modes gated --grid common 과 함께, 출력 results/select_common_grid_D/<HEAD>.
  --test-rule DIR : 고른 뒤에만 — DIR/op_rule.json 과 지금 배포 Rule 운용점을 Metop-C 시험 라벨 v2 로 채점(같은 엔진 engine_v4, 같은 판정
                 rescore_test_labels.judge ±24 h — code/4_test/06_gaprule_test.py 의 Rule 줄과 같은 판정), DIR/test_rule.json. 지금 운용점이
                 results/gaprule 의 Rule 줄과 같은 TP/FP/FN 인지 같이 적음.
Output: results/<select_common_grid | select_v4(--grid old) | select_common_grid_D>/<실행 시작 git HEAD 8자리>/
          {inputs.npz, inputs.json, refs.csv, check.json, grid_<mode>.csv, op_<mode>.json, selected_<modes>.csv}
        results/operating_points.json(발행했을 때; 배포 표 code/5_deploy/02_bundle_final.py 가 이것만 읽음)
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):          # 10_transfer_hand 와 같은 순서
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import opselect as OS  # noqa: E402  운용점 선택 함수(10_transfer_hand 와 같은 것)
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ACTA = _EW / "sem2"
SPEC = ACTA / "results/training_full_1015/all5/madlog_W1_win40"
SEEDS = (0, 1, 2)
FLOOR = 0.0011111111111111111                                   # Metop 배포 표 floor(watchpoint_table.yaml)
BIN, DAY = 900_000, 86_400_000
GAP = 30                                                        # 위성 사이 자료 없는 날
WIN = 40
OPS = ACTA / "results" / "operating_points.json"               # 배포 표(code/5_deploy/02_bundle_final.py)가 읽는 운용점 — 세 모드가 다 고르면 여기에 씀
BUNDLE = ACTA / "data" / "bundles" / "final"
RULE_D = (0.0, 0.1, 0.3, 0.6)                                   # 최소 여유 D[dex] — other_detectors 16_recipe_common_grid.DGRID · 10_transfer_hand.RECIPE_D 와 같음


def current_ops():
    """지금 배포 표(data/bundles/final)의 운용점(비교용, 숫자를 코드에 적지 않음)."""
    import yaml
    out = {}
    for op_mode, m in OS.MODE_TABLE.items():
        w = yaml.safe_load((BUNDLE / m / "watchpoint_table.yaml").read_text(encoding="utf-8"))
        a = yaml.safe_load((BUNDLE / m / f"actionpoint_table_{m}.yaml").read_text(encoding="utf-8"))
        out[op_mode] = OS.op_from_tables(w, a, op_mode)
    return out


def head8():
    return subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True, cwd=ACTA).stdout.strip()


# ---------------------------------------------------------------- 입력: 다섯 기를 한 줄로
def build(work):
    import sweep_full as S
    import tcn
    import torch
    torch.set_num_threads(4)
    oof = {sd: pd.read_parquet(SPEC / f"seed{sd}" / "oof.parquet") for sd in SEEDS}
    mods = {sd: [tcn.load(SPEC / f"seed{sd}" / f"fold{f}.pt")[0].eval() for f in range(5)] for sd in SEEDS}
    cols = {k: [] for k in ("te", "x", "m", "s", "fold", "sat")}
    P = {sd: [] for sd in SEEDS}
    refs, wins, info = [], [], []
    (_, da, db), = S.sw.dev_segments()
    t_next = None
    for i, sat in enumerate(S.sel.TRAIN_SOURCES["all5"]):
        t, x, hand, _ = S.src_raw(sat)
        z, o = OS.zseries(dict(te=t, x=x, floor=FLOOR), work)    # v4 C 코어 배경(Rule·TCN·Rule-gated 표의 배경이 같음 — 10_transfer_hand rule_dev)
        fr = oof[0][oof[0].sat == sat].reset_index(drop=True)
        fold = S.align(t, fr.assign(p=fr.fold.astype(float)))
        fold = np.where(np.isfinite(fold), fold, -1).astype(np.int64)
        ends = np.flatnonzero(np.convolve(np.isfinite(z).astype(np.int64), np.ones(WIN, np.int64), mode="valid") == WIN) + WIN - 1
        X = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(z, WIN)[ends - WIN + 1], dtype=np.float32)[:, None, :]
        no_fold = int((fold[ends] < 0).sum())
        # v4 배경으로 창이 새로 생긴 tick(저장된 OOF 에 줄이 없음, 위성마다 약 0.2–0.4 %)은 앞뒤 OOF 줄의 fold 가 같으면 그 fold(그 fold 모델은
        # 앞뒤 어느 블록도 학습에 쓰지 않음). 다르면 -1 로 두어 상시 TCN 점수 없음 — Rule-gated 재추론에서는 10_transfer_hand 가 -1 을 배포 모델로 씀
        f_ = pd.Series(np.where(fold >= 0, fold, np.nan))
        ff, bf = f_.ffill().to_numpy(), f_.bfill().to_numpy()
        fill = (fold < 0) & np.isfinite(ff) & (ff == bf)
        fold = np.where(fill, np.nan_to_num(ff, nan=-1), fold).astype(np.int64)
        rec = dict(sat=sat, ticks=len(t), regular=bool((np.diff(t) == BIN).all()), windows_v4=len(ends),
                   windows_old=int(len(fr)), windows_v4_no_fold_before=no_fold, windows_v4_no_fold=int((fold[ends] < 0).sum()))
        for sd in SEEDS:
            p = np.full(len(t), np.nan)
            with torch.inference_mode():
                for f in range(5):
                    sel = ends[fold[ends] == f]
                    if len(sel):
                        Xs = X[np.isin(ends, sel)]
                        p[sel] = np.concatenate([torch.softmax(mods[sd][f](torch.as_tensor(Xs[j:j + 8192])), dim=1)[:, 1].numpy()
                                                 for j in range(0, len(Xs), 8192)])
            old = S.align(t, oof[sd][oof[sd].sat == sat].reset_index(drop=True))
            both = np.isfinite(p) & np.isfinite(old)
            rec[f"s{sd}_p_common"] = int(both.sum())
            rec[f"s{sd}_p_equal_1e-6"] = float((np.abs(p[both] - old[both]) < 1e-6).mean()) if both.any() else np.nan
            P[sd].append(p)
        # 한 줄로: 하루 단위로 밀어 앞 위성 끝 + GAP 일 뒤에 시작, 사이는 자료 없는 tick
        off = 0 if t_next is None else int(np.ceil((t_next - t[0]) / DAY)) * DAY
        tt = t + off
        if t_next is not None:
            g = np.arange(cols["te"][-1][-1] + BIN, tt[0], BIN, dtype=np.int64)
            for k, v in (("te", g), ("x", np.full(len(g), np.nan)), ("m", np.full(len(g), np.nan)), ("s", np.full(len(g), np.nan)),
                         ("fold", np.full(len(g), -1, np.int64)), ("sat", np.full(len(g), -1, np.int64))):
                cols[k].append(v)
            for sd in SEEDS:
                P[sd].insert(len(P[sd]) - 1, np.full(len(g), np.nan))
        for k, v in (("te", tt), ("x", x), ("m", o["m"]), ("s", o["s"]), ("fold", fold), ("sat", np.full(len(t), i, np.int64))):
            cols[k].append(np.asarray(v))
        h = hand.copy()
        for c in ("onset_ms", "end_ms", "onset_raw_ms", "end_raw_ms", "ext_end"):
            if c in h:
                h[c] = h[c] + off
        refs.append(h.assign(sat=sat))
        wins.append((da + off, db + off))
        rec.update(offset_days=off // DAY, n_events=len(hand))
        info.append(rec)
        print(rec, flush=True)
        t_next = int(tt[-1]) + GAP * DAY
    A = {k: np.concatenate(v) for k, v in cols.items()}
    for sd in SEEDS:
        A[f"p{sd}"] = np.concatenate(P[sd])
    assert (np.diff(A["te"]) > 0).all()
    return A, pd.concat(refs, ignore_index=True), wins, info


# ---------------------------------------------------------------- 확인: 한 줄로 이은 채점 = 위성마다 채점의 합
def check_concat(A, refs, wins, c):
    import kofn_rule as KR
    import engine_v4 as V4
    # c = 지금 배포 표의 Rule 운용점
    te, x, m, s = A["te"], A["x"], A["m"], A["s"]

    def starts(te_, x_, m_, s_):
        thr = np.where(np.isfinite(m_), np.maximum(10 ** (m_ + c["k"] * np.maximum(s_, 0)), FLOOR), np.nan)   # rule_engine_select 의 식
        n, ne = c["T"] // 15, c["Te"] // 15
        valid = np.isfinite(x_) & np.isfinite(thr)
        return V4.run_kofn_v4(x_, thr, KR.roll(valid, n), KR.roll(valid & (x_ >= thr), n), n, c["q"], ne, c["qe"], V4.missing_run(x_))[0]
    whole = OS.score_wins(te, starts(te, x, m, s), refs, wins)
    tot = dict(tp=0, fp=0, fn=0)
    for i, w in enumerate(wins):
        k = A["sat"] == i
        r = OS.score_wins(te[k], starts(te[k], x[k], m[k], s[k]), refs, [w])
        for key in tot:
            tot[key] += r[key]
    same = all(whole[k] == tot[k] for k in tot)
    return dict(concat_equal=same, concat={k: whole[k] for k in tot}, per_sat_sum=tot, f1_current_rule_v4=whole["f1"])


def eval_op(mode, op, te, x, m, s, P, MP, fold, refs, wins):
    """운용점 하나의 개발 점수(같은 엔진·같은 채점, 시드 평균) — 지금 배포 운용점과 새로 고른 것을 나란히 보려고."""
    if mode == "rule":
        r = [OS.score_wins(te, OS.rule_engine_episodes(x, m, s, FLOOR, op)[0], refs, wins)]
    elif mode == "ai":
        r = [OS.score_wins(te, OS.ai_engine_episodes(P[sd], op, x)[0], refs, wins) for sd in SEEDS]
    else:
        r = [OS.score_wins(te, OS.gated_engine_starts(sd, op["kg"], op, te, x, m, s, FLOOR, P, MP, fold), refs, wins) for sd in SEEDS]
    f = lambda k: float(np.nanmean([v[k] for v in r]))
    return dict(f1=f("f1"), fp=f("fp"), delay_h=f("delay_h"))


def test_rule(run):
    """고른 Rule 운용점(run/op_rule.json)과 지금 배포 운용점을 Metop-C 시험 구간에서 채점 → run/test_rule.json."""
    import sweep_full as S
    import kofn_tcn as KT
    import rescore_test_labels as RT
    rep = S.test_inputs("all5", "hand", 0, with_p=False)[0]
    t, x = np.asarray(rep.t, np.int64), np.asarray(rep.x, float)
    rp, hand, ex, period, _, _ = KT.load_parts("test")[0][0]
    assert np.array_equal(np.asarray(rp.t, np.int64), t)
    (run / "work_test").mkdir(parents=True, exist_ok=True)
    _, o = OS.zseries(dict(te=t, x=x, floor=FLOOR), run / "work_test")      # 탑재 C 코어 배경(05_verify_window.engine_inputs 와 같은 함수)
    out = {}
    for name, op in (("selected", json.loads((run / "op_rule.json").read_text(encoding="utf-8"))), ("current", current_ops()["rule"])):
        st, en = OS.rule_engine_episodes(x, o["m"], o["s"], FLOOR, op)
        r = RT.metrics([RT.judge(t, st, hand, ex, period)])
        out[name] = dict(op=op, **{k: (float(v[0]) if isinstance(v, list) else float(v)) for k, v in r.items()}, n_alerts=int(len(st)))
        print(name, out[name], flush=True)
    g = pd.read_csv(ACTA / "results" / "gaprule" / "test.csv")
    g = g[(g.op == "rule") & (g.variant == "gaprule")].iloc[0]
    c = out["current"]
    out["current_equals_gaprule"] = bool((c["tp"], c["fp"], c["fn"]) == (g.tp, g.fp, g.fn))
    (run / "test_rule.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + chr(10), encoding="utf-8")
    print("current = results/gaprule Rule 줄:", out["current_equals_gaprule"], "→", run / "test_rule.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="rule,ai,gated")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--time-gated", action="store_true")
    ap.add_argument("--grid", choices=["common", "old"], default="common",
                    help="common = 세 방식 공통 격자(opselect.GRID, 기본), old = 방식마다 따로 둔 격자(참고용으로 남겨 둔 것, 재현 경로에는 쓰지 않음)")
    ap.add_argument("--publish", action="store_true", help="세 모드가 다 골라지면 results/operating_points.json 을 바꿔 씀(결과를 확인한 뒤에만)")
    ap.add_argument("--publish-from", metavar="DIR", help="다시 고르지 않고 이미 고른 실행 폴더(op_<모드>.json 셋)를 operating_points.json 으로 발행. "
                    "rule=DIR,ai=DIR,gated=DIR 꼴이면 방식마다 그 폴더의 grid_<방식>.csv 에서 지금 고르는 규칙(opselect.PICK, 기본 개발 F1 1순위)으로 다시 골라 발행")
    ap.add_argument("--rule-D", action="store_true", help="Rule 공통 격자에 최소 여유 D(RULE_D)를 더해 고름 → results/select_common_grid_D")
    ap.add_argument("--gated-D", action="store_true", help="Rule-gated 게이트 임계에 최소 여유 D(RULE_D)를 더해 고름 → results/select_common_grid_D")
    ap.add_argument("--test-rule", metavar="DIR", help="고른 뒤: DIR/op_rule.json 을 Metop-C 시험 라벨로 채점")
    a = ap.parse_args()
    if a.test_rule:
        test_rule(Path(a.test_rule).resolve())
        return
    assert not (a.rule_D and (a.publish or a.grid != "common" or a.modes != "rule")), "--rule-D 는 --modes rule --grid common, 발행 없이만"
    assert not (a.gated_D and (a.publish or a.grid != "common" or a.modes != "gated")), "--gated-D 는 --modes gated --grid common, 발행 없이만"
    if a.publish_from and "=" in a.publish_from:                   # 방식마다 폴더를 따로 받아 grid_<방식>.csv 에서 다시 골라 발행(고르는 규칙 = opselect.PICK)
        srcs = {k_: Path(v_).resolve() for k_, v_ in (it.split("=", 1) for it in a.publish_from.split(","))}
        assert set(srcs) == set(OS.MODE_TABLE), srcs
        ops = {"source": {md: f"results/{p_.parent.name}/{p_.name}" for md, p_ in srcs.items()},
               "engine": "engine_v4(코어 v4 와 tick 마다 같은 평가 엔진)",
               "selection": f"세 방식 공통 격자(opselect.GRID, Rule·Rule-gated 는 최소 여유 D 0·0.1·0.3·0.6 포함), 고르는 규칙 opselect.PICK={OS.PICK}"
                            "(best = 개발 F1 1순위, 같으면 opselect.ORDER), 개발 위성 다섯 기 2013–2018 손라벨, onset ±24 h 1:1 F1(모은 것), "
                            "상시 TCN·Rule-gated 는 OOF 점수 시드 0–2 평균"}
        for md, p_ in srcs.items():
            ops[md] = OS.op_from_grid(md, pd.read_csv(p_ / f"grid_{md}.csv"))
            old = json.loads((p_ / f"op_{md}.json").read_text(encoding="utf-8"))
            print(md, ops[md], "| 그 폴더 op 파일과", "같음" if old == ops[md] else f"다름(op_{md}.json {old})", flush=True)
        OPS.write_text(json.dumps(ops, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"published → {OPS}", flush=True)
        return
    if a.publish_from:
        src = Path(a.publish_from).resolve()
        ops = {"source": f"results/{src.parent.name}/{src.name}", "engine": "engine_v4(코어 v4 와 tick 마다 같은 평가 엔진)",
               "selection": "세 방식 공통 격자(opselect.GRID), 개발 위성 다섯 기 2013–2018 손라벨, onset ±24 h 1:1 F1(모은 것), 상시 TCN·Rule-gated 는 OOF 점수 시드 0–2 평균",
               **{md: json.loads((src / f"op_{md}.json").read_text(encoding="utf-8")) for md in OS.MODE_TABLE}}
        OPS.write_text(json.dumps(ops, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"published {src} → {OPS}", flush=True)
        return
    CURRENT = current_ops()
    out = ACTA / "results" / ("select_common_grid_D" if (a.rule_D or a.gated_D) else "select_common_grid" if a.grid == "common" else "select_v4") / head8()
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    npz = out / "inputs.npz"
    if npz.exists():
        A = dict(np.load(npz))
        refs = pd.read_csv(out / "refs.csv")
        meta = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
        wins = [tuple(w) for w in meta["wins"]]
    else:
        A, refs, wins, info = build(work)
        np.savez_compressed(npz, **A)
        refs.to_csv(out / "refs.csv", index=False, lineterminator="\n")
        (out / "inputs.json").write_text(json.dumps(dict(wins=wins, sats=info, gap_days=GAP), indent=1), encoding="utf-8")
        print(f"inputs {time.time() - t0:.0f}s", flush=True)
    te, x, m, s, fold = A["te"], A["x"], A["m"], A["s"], A["fold"]
    P = {sd: A[f"p{sd}"] for sd in SEEDS}
    MP = {sd: {**{f: SPEC / f"seed{sd}" / f"fold{f}.pt" for f in range(5)}, -1: SPEC / f"seed{sd}" / "deploy.pt"} for sd in SEEDS}
    chk_path = out / "check.json"
    chk = json.loads(chk_path.read_text(encoding="utf-8")) if chk_path.exists() else {}
    if "concat_equal" not in chk:
        chk.update(check_concat(A, refs, wins, CURRENT["rule"]))
        chk_path.write_text(json.dumps(chk, indent=1), encoding="utf-8")
    print("check", chk, flush=True)

    if a.time_gated:                                           # 작업 하나: 시드 0, 게이트 k 0, N 1(후보 1,296개)
        t1 = time.time()
        OS._gated_init(te, x, m, s, FLOOR, P, MP, fold, refs, wins, None)
        _, _, res = OS._gated_job((0, 0.0, 1))
        dt = time.time() - t1
        print(f"gated one job: {len(res)} candidates, {dt:.0f}s → 54 jobs / {a.workers} workers ≈ {54 * dt / a.workers / 3600:.1f} h(작업자가 겹치지 않을 때)", flush=True)
        return

    rows = []
    for mode in a.modes.split(","):
        t1 = time.time()
        if a.grid == "common":
            if mode == "rule":
                op, g = OS.select_rule_grid(a.workers, te, x, m, s, FLOOR, refs, wins, grid=dict(OS.GRID, D=RULE_D) if a.rule_D else OS.GRID)
            elif mode == "ai":
                op, g = OS.select_ai_grid(a.workers, P, te, x, refs, wins)
            else:
                op, g = OS.select_gated_grid(a.workers, SEEDS, te, x, m, s, FLOOR, P, MP, fold, refs, wins,
                                             grid=dict(OS.GRID, D=RULE_D) if a.gated_D else OS.GRID)
            g.to_csv(out / f"grid_{mode}.csv", index=False, lineterminator="\n")
            (out / f"op_{mode}.json").write_text(json.dumps(op, indent=1) + "\n", encoding="utf-8")
            b, c = OS._choose(g), eval_op(mode, CURRENT[mode], te, x, m, s, P, MP, fold, refs, wins)
            rows.append(dict(mode=mode, selected=json.dumps(op), sel_f1=float(b.f1), sel_fp=float(b.fp), sel_delay_h=float(b.delay_h),
                             sel_calls=float(b.calls) if "calls" in b else np.nan, best_f1=float(g.f1.iloc[0]),
                             n_candidates=len(g), current=json.dumps(CURRENT[mode]), cur_f1=c["f1"], cur_fp=c["fp"], cur_delay_h=c["delay_h"],
                             minutes=round((time.time() - t1) / 60, 1)))
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out / f"selected_{a.modes.replace(',', '_')}.csv", index=False, lineterminator="\n")
            continue
        if mode == "rule":
            op, g = OS.rule_engine_select(te, x, m, s, FLOOR, refs, wins)
        elif mode == "ai":
            op, g = OS.select_dev("ai", [P[sd] for sd in SEEDS], te, x, m, s, FLOOR, refs, wins)
        else:
            op, g = OS.gated_engine_select(a.workers, SEEDS, te, x, m, s, FLOOR, P, MP, fold, refs, wins)
        g.to_csv(out / f"grid_{mode}.csv", index=False, lineterminator="\n")
        cur = CURRENT[mode]
        key = {"rule": ["k", "T", "q", "Te", "qe"], "ai": ["ts", "T", "q", "te", "Te", "qe"], "gated": ["kg", "ns", "ms", "me", "ts", "te"]}[mode]
        cur_k = dict(cur) if mode != "gated" else dict(kg=cur["kg"], ns=cur["Tg"] // 15, ms=cur["T"] // 15, me=cur["Te"] // 15, ts=cur["ts"], te=cur["te"])
        hit = g
        for k_ in key:
            hit = hit[np.isclose(hit[k_].astype(float), float(cur_k[k_]))]
        (out / f"op_{mode}.json").write_text(json.dumps(op, indent=1) + "\n", encoding="utf-8")
        rows.append(dict(mode=mode, selected=json.dumps(op), selected_f1=float(g.f1.max()) if "f1" in g else np.nan,
                         current=json.dumps(cur), current_in_grid=len(hit) > 0,
                         current_f1=float(hit.f1.iloc[0]) if len(hit) else np.nan, current_fp=float(hit.fp.iloc[0]) if len(hit) else np.nan,
                         same_as_current=all(np.isclose(float(op[k_]), float(cur[k_])) for k_ in cur if k_ in op),
                         minutes=round((time.time() - t1) / 60, 1)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out / f"selected_{a.modes.replace(',', '_')}.csv", index=False, lineterminator="\n")
    # 세 모드가 이 실행 폴더에서 다 골라졌으면 배포 표가 읽는 운용점 파일을 씀(02_bundle_final.py 가 이것만 읽음)
    if (a.publish or a.grid == "old") and all((out / f"op_{md}.json").exists() for md in OS.MODE_TABLE):
        ops = {"source": f"results/{out.parent.name}/{out.name}", "engine": "engine_v4(코어 v4 와 tick 마다 같은 평가 엔진)",
               "selection": "개발 위성 다섯 기 2013–2018 손라벨, onset ±24 h 1:1 F1(모은 것), 상시 TCN·Rule-gated 는 OOF 점수 시드 0–2 평균",
               **{md: json.loads((out / f"op_{md}.json").read_text(encoding="utf-8")) for md in OS.MODE_TABLE}}
        OPS.write_text(json.dumps(ops, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"→ {OPS}", flush=True)
    print(f"done {time.time() - t0:.0f}s → {out}", flush=True)


if __name__ == "__main__":
    main()
