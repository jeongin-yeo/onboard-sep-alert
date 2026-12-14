"""Draw the three Supplement figures (26 detector records, Jetson and Pixhawk resource curves of the nine replayed intervals) into manuscript/figs/.
  records   자료 26개의 10일 예시 구간(15분 계수율, NOAA 사건 시작 점선). 창 묶음 W1–W6 마다 사건 하나를 골라 그린다.
            묶음 이름은 자기권 안·밖, 순서는 보충자료 표(레시피에 쓴 17 → 뺀 9)와 같다.
  jetson    재생 사례 9개별 Jetson 노드 CPU·보드 전력·RSS 곡선(각 사례·방식의 1회째). 원자료 = results/<폴더>/2026*_<방식>_<사례>_x9000_rep1/
            (proc_log.csv 1 Hz, tegrastats.log 1 Hz VDD_IN, feeder_log.csv 로 벽시계 → 자료 시각).
  pixhawk   같은 사례의 Pixhawk CPU 부하·보드 전력 곡선(c 단계). 원자료 = 비행 기록(cpuload, battery_status 전압 × 전류)과 세션 기록(session.log 의
            사례 시작 'opened svNNN'·끝 'file done' 벽시계), code/mcu/px4_sep_core_bench/c_resources.py 와 같은 전력 정의(PM02D 5 Hz), 표시는 10초 이동 중앙값.
하드웨어 그림은 다시 측정하면 같은 스크립트에 새 폴더를 주어 다시 그린다(--jetson-dir, --px4-session, --px4-ulog).
Usage (from sem2/): python outputs/paper/manuscript/build/make_supplement_figures.py records|jetson|pixhawk [...]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
ACTA, MULTI = EW / "sem2", EW / "other_detectors"
FIGS = Path(__file__).resolve().parents[1] / "figs"
for d in (ACTA / "code/lib", MULTI / "code/lib"):
    sys.path.insert(0, str(d))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
# 본문 그림과 같은 색 계열 — Rule 회색, TCN 파랑, Rule-gated TCN 분홍빨강. 본문의 채움색(paper_style.FILL)은 얇은 선에서
#   안 보여 같은 색상에서 한 단계 진하게(Rule 은 paper_style.EDGE 그대로). 사건 음영은 선 색과 안 겹치게 본문의 회색(EVENT_FILL 계열).
MODES = [("fsm", "Rule", "#6B7077"), ("ai", "TCN", "#4A90DD"), ("gated", "Rule-gated TCN", "#F2706B")]
CASES = json.loads((ACTA / "results/jetson_cases_1018.json").read_text(encoding="utf-8"))["cases"]
CASE_NAME = {"quiet": "quiet", "small": "small event", "large": "large event", "double": "two peaks", "triple": "three peaks",
             "cluster": "four events", "missed": "missed event", "false_alarm": "false alarm", "gap": "data gap"}


# ------------------------------------------------------------------ 자료 26개
# 보충자료의 자료 26개 표와 같은 순서: 레시피에 쓴 17개(자기권 안 11 → 밖 6), 그다음 레시피 선택에서 뺀 9개(16_recipe_common_grid --select-min-f1 0.5 --select-min-events 5)
ORDER = ["Metop-A", "Metop-B", "Metop-C", "NOAA-15", "NOAA-16", "NOAA-17", "NOAA-18", "NOAA-19", "PROBA-1", "REACH-136 W", "GPS ns56 P2",
         "INTEGRAL", "SOHO EPHIN", "Herschel", "Planck", "CRaTER", "BioSentinel",
         "SAMPEX", "CIRBE |λm|≥45°", "CSSWE |λm|≥45°", "AeroCube-6 A", "AeroCube-6 B", "STEREO-A", "STEREO-B", "Rosetta", "Parker Solar Probe"]
EXCLUDED = set(ORDER[17:])
INSIDE = lambda o: o == "LEO" or o.startswith("MEO")


def records(out, shape=(9, 3), size=(7.2, 10.6), name="figS_records", deck=False):                # deck = 가로 배치(큰 글씨, PNG 만 저장)
    import importlib
    import apply_tune as AT
    import uni as U
    import uni_more as UM
    UM.add_sets(all_pods=False)
    M = MULTI / "data"
    S = {s[0]: (s[1], s[2], s[3]) for s in U.SETS}
    S.update({"Metop-A": ("LEO", M / "poes/ticks/metop02_omni_p6_15min.parquet", "omni_p6"),
              "Metop-B": ("LEO", M / "poes/ticks/metop01_omni_p6_15min.parquet", "omni_p6"),
              **{f"NOAA-{n}": ("LEO", M / f"poes/ticks/noaa{n}_omni_p6_15min.parquet", "omni_p6") for n in (15, 16, 17, 18, 19)},
              "CSSWE |λm|≥45°": ("LEO", M / "gap/cubesat/csswe_lat45_bf1-8.parquet", "P1"),
              "AeroCube-6 A": ("LEO", M / "aerocube/ac6a_15min.parquet", "dos3"),
              "AeroCube-6 B": ("LEO", M / "aerocube/ac6b_15min.parquet", "dos3"),
              "Rosetta": ("helio (deep space)", M / "srem/rosetta_15min.parquet", "S14"),          # 16_recipe_common_grid.py --with-far 와 같은 파일·열
              "Parker Solar Probe": ("helio (inner)", M / "psp/psp_15min.parquet", "H15")})
    # 창 묶음: 같은 시기의 자료는 같은 사건이 나오게 한 창(W1–W4)으로 묶고, 지구에서 먼 두 자료는 각자 창(W5·W6)
    W = [("W1", "2023-04-20", "2024-09-27", ["Metop-C", "Metop-B", "NOAA-15", "NOAA-18", "NOAA-19", "PROBA-1", "REACH-136 W", "CIRBE |λm|≥45°",
                                             "GPS ns56 P2", "INTEGRAL", "SOHO EPHIN", "CRaTER", "STEREO-A", "BioSentinel"]),
         ("W2", "2012-09-15", "2013-04-10", ["Metop-A", "NOAA-16", "NOAA-17", "Herschel", "Planck", "STEREO-B", "CSSWE |λm|≥45°"]),
         ("W3", "2014-06-22", "2017-06-30", ["AeroCube-6 A", "AeroCube-6 B"]),
         ("W4", "1992-07-10", "2004-06-28", ["SAMPEX"]),
         ("W5", "2004-05-12", "2016-09-25", ["Rosetta"]),
         ("W6", "2018-09-29", "2026-06-26", ["Parker Solar Probe"])]
    # the 15-min tick files are not stored; stop before drawing if any is missing
    miss = sorted({str(S[nm][1]) for _, _, _, names in W for nm in names if not Path(S[nm][1]).is_file()})
    if miss:
        raise SystemExit("records: missing 15-min tick files (build them with other_detectors/code/0_data):\n  " + "\n  ".join(miss))
    DAY, NDAY = 86_400_000, 10
    cat, _ = importlib.import_module("catalogue_build").parse_html(AT.CAT_HTML.read_text(encoding="utf-8"))
    begins = (cat.begin_time.astype("int64") // 10**6).to_numpy()
    pfu = dict(zip(begins, cat.max_pfu.to_numpy()))
    D = {}
    for _, _, _, names in W:
        for nm in names:
            orbit, path, col = S[nm]
            dd, te = AT.load_ticks(path, None, None)
            D[nm] = dict(te=te.astype(np.int64), x=dd[col].to_numpy(float), orbit=orbit)

    def valid(nm, t0):
        te, x = D[nm]["te"], D[nm]["x"]
        return np.isfinite(x[(te > t0) & (te <= t0 + NDAY * DAY)]).sum() / (NDAY * 96)

    def pick(names, lo, hi):                     # 창 안 NOAA 사건 중 유효 비율(0.1 단위)이 가장 높고, 같으면 최대 플럭스가 큰 사건
        best, bt = (-1.0, -1.0, -1.0), None
        lo_, hi_ = int(pd.Timestamp(lo, tz="UTC").value // 10**6), int(pd.Timestamp(hi, tz="UTC").value // 10**6)
        for b in begins[(begins > lo_ + 3 * DAY) & (begins < hi_ - 7 * DAY)]:
            t0 = int(b) - 3 * DAY
            cube = [n for n in names if n.startswith(("CIRBE", "CSSWE"))]
            rest = [n for n in names if n not in cube] or names
            key = (round(min(valid(n, t0) for n in rest), 1), round(np.mean([valid(n, t0) for n in cube]), 1) if cube else 0.0, float(pfu[b]))
            if key > best:
                best, bt = key, t0
        return bt

    t0s = {nm: pick(names, lo, hi) for _, lo, hi, names in W for nm in names}
    # 12-14: STEREO 는 지구 가까운 채점 기간(표 S5 Period, uni.SETS)만 쓰므로 그 기간 안의 사건 창으로(묶음 창은 기간 밖이었음)
    for nm in ("STEREO-A", "STEREO-B"):
        lo, hi = next((s[4], s[5]) for s in U.SETS if s[0] == nm)
        t0s[nm] = pick([nm], lo, hi)
    fs = 1.45 if deck else 1.0
    info = []

    def draw(ax, k, nm):                                                     # k = 표 S5 의 번호 − 1(칸 위치와 따로)
        t0 = t0s[nm]
        te, x = D[nm]["te"], D[nm]["x"]
        m = (te > t0) & (te <= t0 + NDAY * DAY)
        ax.plot(pd.to_datetime(te[m], unit="ms"), x[m], color="#4a4f57", lw=0.7 if deck else 0.35)
        ev = begins[(begins > t0) & (begins <= t0 + NDAY * DAY)]
        for b in ev:
            ax.axvline(pd.Timestamp(int(b), unit="ms"), color="#1a9e77", ls="--", lw=0.8)
        has = m.any() and np.isfinite(x[m]).any() and np.nanmax(np.where(x[m] > 0, x[m], np.nan), initial=np.nan) > 0
        if has:
            ax.set_yscale("log")
        else:
            ax.text(0.5, 0.5, "no data" if deck else "no data in this window", transform=ax.transAxes, ha="center", va="center", fontsize=6.5 * fs if deck else 7, color="#8a8f97")
            ax.set_yticks([])
        v = valid(nm, t0)
        grp = "inside" if INSIDE(D[nm]["orbit"]) else "outside"
        star = "*" if nm in EXCLUDED else ""
        head = f"({k + 1}) {nm.replace('|λm|≥45°', '').strip()}{star}, {D[nm]['orbit']}"
        when = f"{pd.Timestamp(int(ev[0]), unit='ms'):%Y-%m-%d}, {pfu[ev[0]]:,.0f} pfu; "
        if deck:
            ax.set_title(f"{head}\nNOAA {when}valid {100 * v:.0f} %", fontsize=6.2, loc="left")
        else:                                    # 12-14: 쓴 기록은 사건 날짜·세기를 묶음 제목에, 뺀 기록만 칸마다(인쇄 폭에서 안 잘리게)
            name_, orbit_ = head.split(", ", 1)
            ax.set_title(f"{name_}\n{orbit_}; valid {100 * v:.0f} %" + (f"\nNOAA {when[:-2]}" if nm in EXCLUDED else ""), fontsize=6.5, loc="left")
        if deck:
            ax.set_title(f"{k + 1} {nm.replace('|λm|≥45°', '').strip()}{star}", fontsize=10, loc="left", pad=3)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.set_xlim(pd.Timestamp(t0, unit="ms"), pd.Timestamp(t0 + NDAY * DAY, unit="ms"))
        ax.tick_params(labelsize=5.5 * fs if deck else 6.5, length=2, pad=1)
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(f"{pd.Timestamp(t0, unit='ms').year} (UTC)" if not deck and nm in EXCLUDED else "", fontsize=5.8 if deck else 6.5, labelpad=1)
        if deck:
            ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 6, 11, 16, 21, 26)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m-%d"))
        info.append(dict(n=k + 1, set=nm, orbit=D[nm]["orbit"], group=grp, excluded=nm in EXCLUDED,
                         noaa_begin=[str(pd.Timestamp(int(b), unit="ms")) for b in ev], valid=round(float(v), 3)))

    if deck:
        fig, axs = plt.subplots(*shape, figsize=size, constrained_layout=True)
        for k, nm in enumerate(ORDER):
            draw(axs.flat[k], k, nm)
        for ax in axs.flat[len(ORDER):]:
            ax.axis("off")
        fig.savefig(out / f"{name}.png", dpi=220)
        plt.close(fig)
        return
    # the 17 records used are grouped by event (2012-09-28, 2024-07-23); the 9 excluded ones are in date order; both at print size (5.4 in wide)
    used = [nm for nm in ORDER if nm not in EXCLUDED]
    blocks = {}
    for nm in used:
        blocks.setdefault(t0s[nm], []).append(nm)
    assert len(blocks) == 2, {pd.Timestamp(t, unit="ms"): v for t, v in blocks.items()}
    rows = [-(-len(v) // 3) for v in blocks.values()]
    fig = plt.figure(figsize=(5.4, 0.18 + 1.0 * sum(rows) + 0.25 * len(rows)), layout="constrained")
    for sf, (t0, names) in zip(fig.subfigures(len(rows), 1, height_ratios=[r + 0.25 for r in rows]), sorted(blocks.items())):
        ev = begins[(begins > t0) & (begins <= t0 + NDAY * DAY)]
        sf.suptitle(f"NOAA SPE list event of {pd.Timestamp(int(ev[0]), unit='ms'):%d %B %Y} ({pfu[ev[0]]:,.0f} pfu)", fontsize=7.5, x=0.01, ha="left")
        ax_ = sf.subplots(-(-len(names) // 3), 3, squeeze=False)
        for ax, nm in zip(ax_.flat, names):
            draw(ax, ORDER.index(nm), nm)
        for ax in ax_.flat[len(names):]:
            ax.axis("off")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    excl = sorted((nm for nm in ORDER if nm in EXCLUDED), key=lambda nm: t0s[nm])
    fig, axs = plt.subplots(-(-len(excl) // 3), 3, figsize=(5.4, 0.1 + 1.3 * -(-len(excl) // 3)), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 0.955, 1))                      # 12-14: 오른쪽 칸 제목(왼쪽 맞춤)이 그림 밖으로 안 나가게
    for ax, nm in zip(axs.flat, excl):
        draw(ax, ORDER.index(nm), nm)
    for ax in axs.flat[len(excl):]:
        ax.axis("off")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}_excluded.{ext}", dpi=200)
    plt.close(fig)
    info.sort(key=lambda r: r["n"])
    (out / "figS_records.json").write_text(json.dumps(dict(days=NDAY, sets=info), indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", out / "figS_records.pdf", out / f"{name}_excluded.pdf")


# ------------------------------------------------------------------ 재생 사례 표시용: 사례의 손라벨 사건(시험 라벨 v2)
def label_spans():
    ev = pd.read_csv(ACTA / "outputs/paper/tables_figs/tables/S5_test_events.csv")
    return {int(r.event_id): (pd.Timestamp(r.onset_utc, tz="UTC"), pd.Timestamp(r.end_utc, tz="UTC")) for r in ev.itertuples()}


def _days(t_ms, start):
    return (np.asarray(t_ms, float) - pd.Timestamp(start, tz="UTC").value / 1e6) / 86_400_000


def _shade(ax, case, spans):
    for e in case["events"]:
        if int(e) in spans:
            a, b = spans[int(e)]
            ax.axvspan(_days(a.value / 1e6, case["start"]), _days(b.value / 1e6, case["start"]), color="#E9EAEC", lw=0, zorder=0)


def _roll(t, y, sec):
    s = pd.Series(np.asarray(y, float), index=pd.to_datetime(np.asarray(t, float), unit="s"))
    return s.rolling(f"{int(sec)}s", min_periods=1).median().to_numpy()


def _tegra(path):
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d) .*VDD_IN (\d+)mW", ln)
        if m:
            rows.append((pd.Timestamp(pd.to_datetime(m.group(1), format="%m-%d-%Y %H:%M:%S")).tz_localize("Asia/Seoul").value / 1e9, int(m.group(2)) / 1000))
    return np.array(rows)


def jetson(out, root):
    # the per-run Jetson logs are raw records and are not stored; without them keep the stored figure
    if not any(root.glob("2026*_x9000_rep1")):
        raise SystemExit(f"jetson: no run folders (2026*_<mode>_<interval>_x9000_rep1) under {root}; give --jetson-dir. Nothing written.")
    spans = label_spans()
    fig, axs = plt.subplots(9, 3, figsize=(5.4, 6.6), constrained_layout=True, sharex="row")   # 12-14: 인쇄 크기(\textwidth 5.4 in)
    rtw = [axs[i, 2].twinx() for i in range(len(CASES))]                            # RSS 오른쪽 축(TCN·Rule-gated TCN)
    rss_all = {"fsm": [], "tcn": []}
    for i, case in enumerate(CASES):
        for mode, lab, col in MODES:
            d = sorted(root.glob(f"2026*_{mode}_{case['case']}_x9000_rep1"))
            if not d:
                continue
            d = d[-1]
            fd = pd.read_csv(d / "feeder_log.csv")
            w2d = lambda w: _days(np.interp(w, fd.wall_ts, fd.first_t_ms), case["start"])          # 벽시계 → 자료 시각(일)
            wlo, whi = fd.wall_ts.min(), fd.wall_ts.max()
            pr = pd.read_csv(d / "proc_log.csv")
            pr = pr[pr.name.isin(["wp", "ap", "ai"])]
            g = pr.groupby("wall_ts").agg(cpu=("cpu_pct", "sum"), rss=("rss_kb", "sum")).reset_index()
            g = g[(g.wall_ts >= wlo) & (g.wall_ts <= whi)]
            tg = _tegra(d / "tegrastats.log")
            tg = tg[(tg[:, 0] >= wlo) & (tg[:, 0] <= whi)]
            axs[i, 0].plot(w2d(g.wall_ts), _roll(g.wall_ts, g.cpu, 10), color=col, lw=0.9, label=lab)
            axs[i, 1].plot(w2d(tg[:, 0]), _roll(tg[:, 0], tg[:, 1], 10), color=col, lw=0.9)
            # RSS of the Rule (about 120 MB) and of the TCN variants (about 470 MB) differ too much for one axis: Rule on the left axis, TCN and Rule-gated TCN on the right
            ax = axs[i, 2] if mode == "fsm" else rtw[i]
            ax.plot(w2d(g.wall_ts), g.rss / 1024, color=col, lw=0.9)
            rss_all["fsm" if mode == "fsm" else "tcn"].append((g.rss / 1024).to_numpy())
        for j, lim in enumerate([(0, 48), (3.15, 3.45), None]):                    # 행끼리 같은 축(시작 직후 전력 봉우리는 잘림 — 캡션에 밝힘)
            _shade(axs[i, j], case, spans)
            if lim:
                axs[i, j].set_ylim(*lim)
            axs[i, j].tick_params(labelsize=6.5, length=2, pad=1)
        axs[i, 0].set_ylabel(f"{CASE_NAME[case['case']]}", fontsize=7)
    for k, axes in (("fsm", axs[:, 2]), ("tcn", rtw)):                           # 두 축 모두 행끼리 같은 범위
        v = np.concatenate(rss_all[k])
        lo, hi = np.nanmin(v), np.nanmax(v)
        pad = max(2.0, 0.15 * (hi - lo))
        c = MODES[0][2] if k == "fsm" else MODES[1][2]
        for ax in axes:
            ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(axis="y", labelsize=6.5, length=2, pad=1, colors=c)
    for j, t in enumerate(["CPU of the nodes (%)", "Board power (W)", "RSS of the nodes (MB)"]):   # 12-14: 왼쪽·오른쪽 축 설명은 그림 설명에(인쇄 폭에서 잘림)
        axs[0, j].set_title(t, fontsize=7.5)
        axs[-1, j].set_xlabel("Days of replayed data", fontsize=7)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), fontsize=7.5, loc="outside upper center", ncol=3, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figS_jetson_cases.{ext}", dpi=200)
    print("saved", out / "figS_jetson_cases.pdf")


def pixhawk(out, session, ulog):
    # the flight log is not stored; without it the stored extract of its two topics (<stem>_topics.npz, code/lib/ulog_topics.py) is read
    import ulog_topics
    for p in (session / "session.log", ulog_topics.source(ulog) or ulog):
        if not p.is_file():
            raise SystemExit(f"pixhawk: missing {p}; give --px4-session and --px4-ulog. Nothing written.")
    spans = label_spans()
    log = (session / "session.log").read_text(encoding="utf-8", errors="replace").splitlines()
    sec = lambda ln: float(re.match(r"\[\S+\s+([\d.]+)\]", ln).group(1))
    idle0 = next(sec(ln) for ln in log if "c idle before: idle" in ln)
    res = json.loads((session.parents[0] / "analysis" / f"c_{ulog.stem}.json").read_text(encoding="utf-8"))
    off = idle0 - res["phases"][0]["t_start_s"]                         # 세션 초 − 비행 기록 초(첫 대기 단계 시작을 맞춤)
    runs, cur = {}, {}
    for ln in log:
        m = re.search(r"c (\w+) mode (\d) rep (\d): opened (sv\d+)", ln)
        if m:
            cur[m.group(4)] = (m.group(1), int(m.group(2)), int(m.group(3)), sec(ln))
        m = re.search(r"SEP svc (sv\d+) file done", ln)
        if m and m.group(1) in cur:
            c, mo, rp, a = cur.pop(m.group(1))
            runs[(c, mo, rp)] = (a - off, sec(ln) - off)
    t0, dl = ulog_topics.load(ulog, ["battery_status", "cpuload"])
    cl = dl["cpuload"]
    tc, load = (cl["timestamp"] - t0) / 1e6, 100 * cl["load"]
    bs = dl["battery_status"]
    tb = (bs["timestamp"] - t0) / 1e6
    ok = (bs["connected"] == 1) & (bs["voltage_v"] > 1.0)
    pw = np.where(ok, bs["voltage_v"] * bs["current_a"], np.nan)
    mode_no = {"fsm": 3, "ai": 4, "gated": 2}                                   # c_resources.MODE: m3 Rule, m4 TCN, m2 Rule-gated
    fig, axs = plt.subplots(9, 2, figsize=(5.4, 6.6), constrained_layout=True, sharex="row")   # 12-14: 인쇄 크기
    for i, case in enumerate(CASES):
        for mode, lab, col in MODES:
            key = (case["case"], mode_no[mode], 1)
            if key not in runs:
                continue
            a, b = runs[key]
            frac = lambda t: _days(pd.Timestamp(case["start"], tz="UTC").value / 1e6 + (t - a) / (b - a) * case["days_total_ms"], case["start"])
            mc = (tc >= a) & (tc <= b)
            mb = (tb >= a) & (tb <= b)
            print(key, f"{a:.0f}-{b:.0f} s", "CPU", np.round(np.nanpercentile(_roll(tc[mc], load[mc], 10), [0, 50, 100]), 1),
                  "W", np.round(np.nanpercentile(_roll(tb[mb], pw[mb], 10), [0, 50, 95, 100]), 2))
            axs[i, 0].plot(frac(tc[mc]), _roll(tc[mc], load[mc], 10), color=col, lw=0.9, label=lab)
            axs[i, 1].plot(frac(tb[mb]), _roll(tb[mb], pw[mb], 10), color=col, lw=0.9)
        for j, lim in enumerate([(44, 54), (3.7, 4.5)]):                           # 행끼리 같은 축(시작 직후 전력 봉우리는 잘림)
            _shade(axs[i, j], case, spans)
            axs[i, j].set_ylim(*lim)
            axs[i, j].tick_params(labelsize=6.5, length=2, pad=1)
        axs[i, 0].set_ylabel(f"{CASE_NAME[case['case']]}", fontsize=7)
    for j, t in enumerate(["CPU load of the flight computer (%)", "Board power (W)"]):
        axs[0, j].set_title(t, fontsize=7.5)
        axs[-1, j].set_xlabel("Days of replayed data", fontsize=7)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), fontsize=7.5, loc="outside upper center", ncol=3, frameon=False)   # 범례는 그림 위 바깥(칸 안에서는 TCN 선과 겹침)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figS_pixhawk_cases.{ext}", dpi=200)
    print("saved", out / "figS_pixhawk_cases.pdf", "runs", len(runs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["records", "jetson", "pixhawk"])
    # default = the runs at the published operating points (same set as "jetson_tag" in results/hw_distribution.json)
    ap.add_argument("--jetson-dir", default=str(ACTA / "results/resource_acta_op1208"))
    ap.add_argument("--px4-session", default=str(ACTA / "results/px4_board_1209/session_235425"))
    ap.add_argument("--px4-ulog", default=str(ACTA / "results/px4_board_1209/sd/BC/log/2026-12-09/14_56_01.ulg"))   # not in the repository; its extract is
    a = ap.parse_args()
    FIGS.mkdir(exist_ok=True)
    for c in CASES:                                                             # 재생 구간 = start ~ end(첫날은 배경 준비)
        c["days_total_ms"] = (pd.Timestamp(c["end"], tz="UTC") - pd.Timestamp(c["start"], tz="UTC")).value / 1e6
    if a.what == "records":
        records(FIGS)
    elif a.what == "jetson":
        jetson(FIGS, Path(a.jetson_dir))
    else:
        pixhawk(FIGS, Path(a.px4_session), Path(a.px4_ulog))


if __name__ == "__main__":
    main()
