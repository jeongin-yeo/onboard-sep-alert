"""Apply the final operating points unchanged (no retraining, no retuning) to each SAMPEX PET proton channel and score against the NOAA SEP list.
다른 검출기 적용 시험: SAMPEX PET 양성자 채널 각각에 최종 운용점(Jetson 묶음)을 재학습·재조정 없이 그대로 적용.

개발(all5 2013–2018)·시험(Metop03 2019–2026) 자료는 모두 SEM-2 MEPED omni P6 이다. 기간이 겹치지 않고 설계도 다른 검출기
(SAMPEX PET, 1992-07-08 ~ 2004-06-28, 공식 과학 자료 기간)에 같은 코어·같은 표·같은 deploy.pt 를 그대로 쓴다.
배경 m·s 는 원래 설계대로 각 채널 자료에서 매일 스스로 구한다. 채널은 묶음의 omni_p6 자리에 넣는다.
채널: PLO(양성자 19–28 MeV), PHI(28–60 MeV), RNG(양성자 >60 MeV·전자 >15 MeV), PEN(양성자 >85 MeV·전자 >30 MeV). 각각 따로.
모드: 묶음(BUNDLE)의 {always_on_rule, always_on_classifier, gated}(표·모델 그대로, onboard_detector 코어로 tick 마다).

표본 → tick (결과를 보기 전에 고정):
  - 값 = counts/6 s ÷ 6 s [#/s]. 라이브타임 보정은 하지 않는다(원본 Live 열에도 범위 밖 값이 있어 보정이 오히려 잡음을 넣음).
  - 결측: 원본 -9999, Live = 0(계수 0 frame 과 같은 뜻의 0 채움), 2^20 counts/6 s 이상(압축 해제 오류로 보이는 값.
    같은 기간 큰 SEP 1992-10-30 2680 pfu 에서도 PLO 최대 5184 counts/6 s 라 물리 값과 겹치지 않음).
  - 표본 시각 = 6초 누적의 가운데(시작 + 3 s). 같은 시각이 둘이면 앞의 것.
  - 15분 bin 평균과 유효 조건은 코어 resample_batch 그대로(명목 150 표본의 3/4 = 113 표본 이상, 교정 표본 없음).
  - floor 는 묶음 값(1/900 #/s) 그대로: PET 도 1 count / 15분 = 1/900 #/s 라 같다.
  - POES 의 계수 0 frame 규칙(유효 bin 평균 = 0 이면 결측)은 쓰지 않는다. PET 의 결측은 -9999·Live 0 으로 표시되고,
    PEN 같은 채널은 조용할 때 15분 0 계수가 실제 값일 수 있다.
하루 배경 자료 조건(--bg-frac): A = 설계 그대로 3/4(지난 하루 유효 tick 72개 이상, results/sampex/sampex_1019),
  B = 1/2(48개 이상, results/sampex/sampex_1019_bg1of2). PET 는 1993년부터 궤도마다 저위도 28–34분이 빠져 하루 유효 tick 이 47–55개라
  3/4 이면 1996년 이후 배경이 거의 없다(판정 보류). B 는 이 자료 충분성 값 하나만 바꾸고(결과 전에 고정) 판정 임계·tick 수·모델은
  그대로다. 코어 파일은 고치지 않고 이 프로세스 안에서만 onboard_detector.background.MIN_VALID_FRACTION 을 바꾼다.
  15분 bin 의 3/4 유효 조건(resample)은 A·B 모두 그대로.
채점: NOAA SWPC SEP 목록(sem2/data/catalogue/sep_page_20260930.html, 이미 받은 페이지)의 같은 기간 이벤트, 기존 카탈로그 채점과 같은
  match.catalogue_refs·prepare_refs·score_arrays·pool(±24 h, 1:1). 손라벨이 없어 카탈로그 채점만 있다.
  비교 기준은 Metop03 의 카탈로그 채점.
Usage (from other_detectors/):
  python code/lib/sampex_apply.py [--channels PLO,PHI,RNG,PEN] [--modes always_on_rule,always_on_classifier,gated] [--bg-frac 1/2]
Output: results/sampex/sampex_1019[_bg1of2]/{summary.csv, alerts.csv, ticks_<ch>.parquet, manifest.json},
        data/sampex_catalogue/noaa_sep_catalogue_1992_2004.csv
"""
from __future__ import annotations
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse, importlib, json, sys, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sampex_paths import ACTA, CAT, DATA, RES
import match, poes_io  # noqa: E402
from operating import Replay, prepare_refs, score_arrays, pool
from onboard_detector import tables as tbm, classifier as clm, background as bgm
from onboard_detector.resample import resample_batch
from onboard_detector.step import Detector
from onboard_detector.actionpoint import ALERT

PQ = DATA / "pet_parquet"
BUNDLE = ACTA / "jetson_bundle_1017"
OUT = RES / "sampex_1019"
CAT_HTML = ACTA / "data" / "catalogue" / "sep_page_20260930.html"
CAT_OUT = CAT / "noaa_sep_catalogue_1992_2004.csv"
SLOT = "omni_p6"                              # 묶음의 채널 자리
CHANNELS = ["PLO", "PHI", "RNG", "PEN"]
MODES = ["always_on_rule", "always_on_classifier", "gated"]
START, END = "1992-07-08", "2004-06-29"        # 첫 묶음 시작일 ~ 공식 과학 자료 마지막 묶음 끝(2004-180)
DT_S = 6.0
GLITCH = 2 ** 20                               # counts/6 s, 이상이면 결측
BIN_MS = 900_000
NOMINAL = int(BIN_MS // (DT_S * 1000))         # 150


def catalogue():
    b = importlib.import_module("catalogue_build")
    full, _ = b.parse_html(CAT_HTML.read_text(encoding="utf-8"))
    lo, hi = pd.Timestamp(START, tz="UTC"), pd.Timestamp(END, tz="UTC")
    cat = full[(full.begin_time >= lo) & (full.begin_time < hi)].reset_index(drop=True)
    cat.insert(0, "catalogue_id", range(1, len(cat) + 1))
    out = cat.copy()
    for c in ("begin_time", "max_time", "flare_time"):
        out[c] = out[c].map(lambda t: t.isoformat() if pd.notna(t) else "")
    out.to_csv(CAT_OUT, index=False, encoding="utf-8", lineterminator="\n")
    return match.catalogue_refs(pd.read_csv(CAT_OUT), BIN_MS).assign(end_ms=np.nan)


def load_pet(channels):
    files = sorted(PQ.glob("RSSet_6sec_*.parquet"))
    d = pd.concat([pd.read_parquet(f, columns=["begin_ms", "Live", *channels]) for f in files], ignore_index=True)
    d = d.sort_values("begin_ms", kind="stable").drop_duplicates("begin_ms", keep="first").reset_index(drop=True)
    t = d.begin_ms.to_numpy(np.int64) + int(DT_S * 1000 / 2)
    dead = d.Live.to_numpy() == 0
    vals = {}
    for ch in channels:
        c = d[ch].to_numpy(np.float64)
        bad = (c < 0) | dead | (c >= GLITCH)
        vals[ch] = np.where(bad, np.nan, c / DT_S)
    return t, vals, {"n_samples": int(len(d)), "n_files": len(files)}


def ticks(t, v):
    lo = int(pd.Timestamp(START, tz="UTC").value // 10**6) + BIN_MS
    hi = int(pd.Timestamp(END, tz="UTC").value // 10**6)
    sel = (t >= lo - BIN_MS) & (t < hi)
    r = resample_batch(t[sel], v[sel], np.zeros(int(sel.sum()), np.int8), BIN_MS, NOMINAL, lo, hi)
    return r["t_end_ms"], r["mean"]


def run(mode, t_end, x):
    w = poes_io.load_tables(BUNDLE / mode / "watchpoint_table.yaml", BUNDLE / mode / f"actionpoint_table_{mode}.yaml")
    tb = tbm.from_tables(w["watchpoint"], w["actionpoint"], mode)
    clf = None
    if mode != "always_on_rule":
        import tcn
        net, meta = tcn.load(BUNDLE / mode / "deploy.pt")
        clf = clm.from_tables(tcn.TorchModel(net), tb, meta)
    det = Detector(tb.channels, tb.ap, tb.bin_ms, NOMINAL, classifier=clf, watchpoints=tb.watchpoints,
                   classifier_inputs=tb.classifier_inputs)
    n = len(t_end)
    thr, m, s = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    state = np.empty(n, dtype=object)
    starts, ends, prev = [], [], None
    for i in range(n):
        tk = det.step_tick(int(t_end[i]), {SLOT: float(x[i])})
        c = tk.channels[SLOT]
        thr[i], m[i], s[i], state[i] = c.threshold, c.m, c.s, tk.ap.state
        if tk.ap.state == ALERT and prev != ALERT:
            starts.append(i)
        if "ALERT_CLEARED" in tk.ap.events:
            ends.append(i)
        prev = tk.ap.state
    if len(ends) < len(starts):
        ends.append(n)
    p = np.full(n, np.nan)
    if clf is not None:
        idx = np.searchsorted(t_end, np.fromiter(clf.probs.keys(), np.int64))
        p[idx] = np.fromiter(clf.probs.values(), float)
    gate = np.isin(state, ["PRE_ALERT", "ALERT"]) if mode == "gated" else np.zeros(n, bool)
    return dict(starts=np.asarray(starts, int), ends=np.asarray(ends, int), thr=thr, m=m, s=s, p=p, state=state,
                n_infer=int(clf.n_infer) if clf is not None else 0, gate=gate,
                k=tb.channels[SLOT].k, floor=tb.channels[SLOT].floor)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--channels", default=",".join(CHANNELS))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--bg-frac", default="3/4", help="하루 배경 자료 조건(유효 tick 비율 하한), 기본 3/4 = 설계 그대로")
    args = ap.parse_args()
    global OUT
    fa, fb = (int(v) for v in args.bg_frac.split("/"))
    if (fa, fb) != bgm.MIN_VALID_FRACTION:
        bgm.MIN_VALID_FRACTION = (fa, fb)          # 이 프로세스 안에서만(코어 파일은 그대로)
        OUT = OUT.parent / f"{OUT.name}_bg{fa}of{fb}"
    print(f"하루 배경 조건 {bgm.MIN_VALID_FRACTION}: 지난 하루 유효 tick {bgm.min_valid_bins(1.0, BIN_MS)}개 이상 -> {OUT}", flush=True)
    chans, modes = args.channels.split(","), args.modes.split(",")
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cat = catalogue()
    t, vals, info = load_pet(chans)
    print(f"PET 표본 {info['n_samples']} 개({info['n_files']} 묶음), 카탈로그 {len(cat)} 개", flush=True)
    rows, alerts = [], []
    for ch in chans:
        te, x = ticks(t, vals[ch])
        period = (int(te[0]), int(te[-1]))
        refs, exc = prepare_refs(cat, period)
        obs = np.isfinite(x)
        cover = [bool(obs[(te > o - 3_600_000) & (te <= o + 24 * 3_600_000)].any()) for o in refs.onset_ms]
        tick_df = pd.DataFrame({"t_end_ms": te, "x": x})
        for mode in modes:
            r = run(mode, te, x)
            rep = Replay(te, x, r["thr"], r["p"])
            pmode = "ai" if mode == "always_on_classifier" else "fsm"
            res = score_arrays(rep, r["starts"], r["ends"], [], refs, exc, period)
            P = pool([res], pmode)
            pairs = match.match_onsets(te[r["starts"]], refs.onset_ms.to_numpy(np.int64), int(match.TOL_H * match.H_MS))
            for i, (a, b) in enumerate(zip(r["starts"], r["ends"])):
                j = pairs.get(i)
                alerts.append({"channel": ch, "mode": mode,
                               "start_utc": pd.Timestamp(int(te[a]), unit="ms", tz="UTC").isoformat(),
                               "end_utc": pd.Timestamp(int(te[min(b, len(te) - 1)]), unit="ms", tz="UTC").isoformat(),
                               "censored_end": bool(b >= len(te)),
                               "catalogue_id": int(refs.ref_id.iloc[j]) if j is not None else None})
            rows.append({"channel": ch, "mode": mode, "n_ticks": int(len(te)), "valid_frac": float(obs.mean()),
                         "bg_frac": float(np.isfinite(r["thr"]).mean()), "n_alerts": int(len(r["starts"])),
                         "n_cat": int(len(refs)), "n_cat_no_data": int(len(cover) - sum(cover)),
                         "tp": P["tp"], "fp": P["fp"], "fn": P["fn"], "f1": P["strict_f1"], "pod": P["strict_pod"],
                         "far": P["strict_far"], "fp_per_day": P["strict_fp_per_obs_day"],
                         "delay_med_h": P["delays_median_h"], "alert_frac": P["alert_occupancy_frac"],
                         "infer": r["n_infer"] / len(te), "gate_open": float(r["gate"].mean()), "k": r["k"],
                         "floor": r["floor"], "seconds": round(time.time() - t0, 1)})
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, ensure_ascii=False),
                  flush=True)
            if mode == "always_on_rule":
                tick_df = tick_df.assign(m=r["m"], s=r["s"], thr=r["thr"])
            tick_df[f"state_{mode}"] = r["state"].astype(str)
            if mode != "always_on_rule":
                tick_df[f"p_{mode}"] = r["p"]
        tick_df.to_parquet(OUT / f"ticks_{ch}.parquet", index=False)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(alerts).to_csv(OUT / "alerts.csv", index=False, lineterminator="\n")
    man = {"created_utc": datetime.now(timezone.utc).isoformat(), "git": poes_io.git_info(), "core_sha256": poes_io.core_sha256(),
           "command": {"argv": [sys.executable, *sys.argv]}, "bg_min_valid_fraction": list(bgm.MIN_VALID_FRACTION),
           "bg_min_valid_ticks_per_day": bgm.min_valid_bins(1.0, BIN_MS), "period": [START, END], "channels": chans, "modes": modes,
           "pet_parquet_manifest_sha256": poes_io.sha256_text(PQ / "_pet_parquet_manifest.json"),
           "bundle_manifest_sha256": {m: poes_io.sha256_text(BUNDLE / m / "bundle_manifest.json") for m in modes},
           "catalogue": {"html": CAT_HTML.name, "html_sha256": poes_io.sha256_text(CAT_HTML), "csv": CAT_OUT.name,
                         "csv_sha256": poes_io.sha256_text(CAT_OUT), "n": int(len(cat))},
           "rules": {"value": "counts/6 s / 6 s [#/s], 라이브타임 보정 없음", "missing": "-9999, Live = 0, counts >= 2^20",
                     "time": "6초 누적 가운데(시작 + 3 s)", "bin": "15 min, 명목 150 표본의 3/4", "zero_frame_rule": "쓰지 않음"},
           **info, "seconds": round(time.time() - t0, 1)}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
