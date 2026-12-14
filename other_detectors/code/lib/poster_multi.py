"""Draw how detectors in several orbits see the same SEP event: 15-minute count rate, recipe threshold, recipe alerts and the NOAA event begin.
같은 SEP 사건을 여러 궤도의 검출기가 어떻게 보는지 — 15분 log 계수율, 전날 하루 배경으로 정한
레시피 임계(저궤도 10^(m + max(1.0 s, 0.1)), 그 밖 10^(m + 0.6)), 레시피 경보 구간, NOAA 목록 begin.
레시피·선택 규칙은 uni_switch / uni_recipe 그대로(튜닝 없음). 사건은 자료가 가장 많이 겹치는 NOAA 목록 사건으로 고른다.
Usage (from other_detectors/):
       python code/lib/poster_multi.py scan        → 사건별 겹치는 자료 수
       python code/lib/poster_multi.py plot <begin YYYY-MM-DD> [out.png]            (임계선과 엔진 레시피 경보)
       python code/lib/poster_multi.py plot7 <begin YYYY-MM-DD> <out.png> [자료,자료,...]   (경보 칸과 사건별 판정, C 코어 v4 실행의 경보;
                                             results/uni_1031/recipe_core_v4.json 과 core_v4/ 의 tick 출력이 있어야 한다)
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uni as U  # noqa: E402

LEO = {"Metop-C", "PROBA-1", "SAMPEX", "CIRBE |λm|≥45°", "NOAA-18"}
# 개발 위성 NOAA-18(2013–2018): code/0_data/11_build_poes_15min.py 의 전체 기록 파일에서 그 기간을 읽는다.
# 파일이 없으면 그림에서 NOAA-18 칸이 말없이 빠지지 않게 멈춘다.
_N18 = U.MULTI / "data" / "poes" / "ticks" / "noaa18_omni_p6_15min.parquet"
if not _N18.exists():
    raise FileNotFoundError(f"{_N18} 없음: python code/0_data/10_download_poes.py l1a l2 noaa18 → 11_build_poes_15min.py")
if not any(s[0] == "NOAA-18" for s in U.SETS):
    U.SETS.append(("NOAA-18", "LEO", _N18, "omni_p6", "2013-01-01 00:15", "2019-01-01 00:00", "POES development spacecraft"))
SHOW = ["NOAA-18", "Metop-C", "PROBA-1", "INTEGRAL", "SOHO EPHIN", "Herschel", "Planck", "CRaTER", "BioSentinel"]   # STEREO-A: 목록 불일치(지구에서 ~20°)로 7월부터 경보가 이어져 뺌
F1 = {"NOAA-18": 0.86, "Metop-C": 0.72, "PROBA-1": 0.64, "INTEGRAL": 0.74, "SOHO EPHIN": 0.58, "CRaTER": 0.75, "BioSentinel": 0.69,   # 미션 전체, NOAA 목록 기준(uni_1031/recipe_1109.md, LEO 도 k-of-N)
      "Herschel": 0.82, "Planck": 0.82}
NAME_ORBIT = {"helio (trailing)": "helio.", "Moon": "Moon"}
H = 3_600_000


def recipe(z, leo):
    off = np.maximum(1.0 * np.maximum(z["s"], 0), 0.1) if leo else np.full(len(z["m"]), 0.6)
    thr = np.where(np.isfinite(z["m"]), np.maximum(10 ** (z["m"] + off), z["floor"]), np.nan)
    a, b = U.run_rule(z["x"], thr, 24, 0.6, 8, 0.2, 0.75) if leo else U.run_rule(z["x"], thr, 24, 0.8, 16, 0.2, 0.75)
    return thr, a, b


def v4_f1(k):
    """칸 제목 F1 = 통일 결측 규칙 C 코어 실행(results/uni_1031/recipe_core_v4.json, NOAA 목록 채점).
    위의 F1 사전(엔진 값을 손으로 옮긴 것)은 쓰지 않는다."""
    import json
    rows = json.loads((U.OUT / "recipe_core_v4.json").read_text(encoding="utf-8"))
    hit = [r for r in rows if r["set"].startswith(k)]
    return hit[0]["f1_core"] if len(hit) == 1 else None


def v4_alerts(k, n):
    """경보 구간 = 같은 C 코어 실행의 tick 출력(results/uni_1031/core_v4/set<i>_recipe_out.bin, recipe_core.REC)."""
    import recipe_core as RC
    i = sets()[k][0]
    o = np.fromfile(U.OUT / "core_v4" / f"set{i}_recipe_out.bin", dtype=RC.REC)
    assert len(o) == n, (k, len(o), n)
    a, b = RC.episodes(o["state"])
    return a, b


def sets():
    out = {}
    for i, s in enumerate(U.SETS):
        if s[0] in SHOW:
            if not Path(s[2]).exists():                  # 자료가 없으면 그림에서 칸이 말없이 빠지지 않게 멈춘다
                raise FileNotFoundError(f"그림 자료 없음: {s[0]} {s[2]}")
            out[s[0]] = (i, s[1])
    return out


def scan():
    S = sets()
    Z = {k: U.load(i) for k, (i, _) in S.items()}
    cat = pd.read_csv((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")) if hasattr(U, "ACTA") else None
    begins = sorted(set(int(v) for z in Z.values() for v in z["refs"].onset_ms.to_numpy()))
    rows = []
    for b in begins:
        have = []
        for k, z in Z.items():
            w = (z["te"] >= b - 2 * 24 * H) & (z["te"] < b + 4 * 24 * H)
            if w.sum() > 0.7 * 6 * 96 and np.isfinite(z["x"][w]).mean() > 0.7 and np.isfinite(z["m"][w]).mean() > 0.7:
                have.append(k)
        rows.append((pd.to_datetime(b, unit="ms"), len(have), ",".join(have)))
    d = pd.DataFrame(rows, columns=["begin", "n", "sets"]).sort_values(["n", "begin"], ascending=[False, False])
    print(d.head(25).to_string(index=False))


def plot(begin, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.ticker
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    S = sets()
    b0 = int(pd.Timestamp(begin).value // 10**6)
    lo, hi = b0 - 2 * 24 * H, b0 + 5 * 24 * H
    use = []
    for k, (i, orbit) in S.items():
        z = U.load(i)
        w = (z["te"] >= lo) & (z["te"] < hi)
        if w.sum() > 0.7 * 7 * 96 and np.isfinite(z["x"][w]).mean() > 0.7 and np.isfinite(z["m"][w]).mean() > 0.7:
            use.append((k, orbit, z))
    order = {"LEO": 0, "HEO": 1, "L1": 2, "L2": 3, "Moon": 4}
    use.sort(key=lambda u: order.get(u[1], 5))
    n = len(use)
    nr = (n + 1) // 2
    plt.rcParams.update({"font.family": "Arial", "font.size": 11})
    fig, A = plt.subplots(nr, 2, figsize=(6.6, 1.25 * nr + 0.75), sharex=True, gridspec_kw=dict(hspace=0.16, wspace=0.18))
    axs = A.T.ravel()        # 왼쪽 열부터: 저궤도·고타원 → L1·달·태양 궤도
    rows = []
    for ax, (k, orbit, z) in zip(axs, use):
        leo = k in LEO
        thr, a, bb = recipe(z, leo)
        w = (z["te"] >= lo) & (z["te"] < hi)
        t = pd.to_datetime(z["te"][w], unit="ms")
        ax.plot(t, z["x"][w], color="#55595F", lw=0.5)
        ax.plot(t, thr[w], color="#B0413E", lw=1.2, drawstyle="steps-pre")
        ax.set_yscale("log")
        yl = ax.get_ylim()
        for s_, e_ in zip(a, bb):
            ts, tn = z["te"][s_], z["te"][min(e_, len(z["te"]) - 1)]
            if tn < lo or ts > hi:
                continue
            x0, x1 = mdates.date2num(pd.to_datetime(max(ts, lo), unit="ms")), mdates.date2num(pd.to_datetime(min(tn, hi), unit="ms"))
            ax.axvspan(x0, x1, color="#F2C6C4", alpha=0.6, lw=0, zorder=0)
            ax.axvline(x0, color="#B0413E", lw=1.4)
            rows.append(dict(set=k, alert_start=pd.to_datetime(ts, unit="ms"), alert_end=pd.to_datetime(tn, unit="ms")))
        for r in z["refs"].onset_ms.to_numpy():
            if lo <= r < hi:
                ax.axvline(pd.to_datetime(int(r), unit="ms"), color="#1A9A6C", lw=1.1, ls="--")
        ax.set_ylim(yl)
        ax.text(0.02, 0.95, f"{k} · {NAME_ORBIT.get(orbit, orbit)}", transform=ax.transAxes, va="top", fontsize=11, fontweight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
        ax.tick_params(axis="y", labelsize=9.5)
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=4))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axs[len(use):]:
        ax.set_visible(False)
    for ax in A[-1]:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.set_xlim(pd.to_datetime(lo, unit="ms"), pd.to_datetime(hi, unit="ms"))
    fig.text(0.55, 0.012, f"{pd.Timestamp(begin):%B %Y} (UTC)", ha="center", fontsize=11)
    fig.text(0.01, 0.5, "15-min count rate (log)", rotation=90, va="center", fontsize=11)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color="#B0413E", lw=1.2, label="recipe threshold"), Patch(fc="#F2C6C4", label="alert"),
         Line2D([], [], color="#1A9A6C", lw=1.1, ls="--", label="NOAA begin")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.55, 1.0))
    fig.subplots_adjust(left=0.1, right=0.955, top=1 - 0.4 / fig.get_figheight(), bottom=0.55 / fig.get_figheight())
    fig.savefig(out, dpi=300)
    pd.DataFrame(rows).to_csv(Path(out).with_suffix(".csv"), index=False)
    print("saved", out, [u[0] for u in use])


def plot7(begin, out, only=None):
    """위 = 15분 log 계수(회색), NOAA begin(초록 점선)과 ±24 h(분홍), 아래 = Rule 레시피 경보 칸 하나와
    NOAA 사건별 판정(경보 시작이 begin ±24 h 안이면 TP). 임계선은 그리지 않는다(선이 너무 많아진다). TCN 은 다른 검출기에서
    돌리지 않음(Metop 모델이 옮겨지지 않아 레시피는 Rule 만)."""
    sys.path.insert(0, str(((_EW / "sem2/outputs/deck/talk_figs"))))
    import deck_figs_base as F5
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    st = F5.st

    class C(st.Ctx):
        def __init__(self):
            super().__init__("talk")
            self.title, self.axis, self.tick, self.legend, self.annot = 12, 11.5, 10.5, 10, 11
    st.apply(C())
    S = sets()
    b0 = int(pd.Timestamp(begin).value // 10**6)
    lo, hi = b0 - 2 * 24 * H, b0 + 5 * 24 * H
    use = []
    for k, (i, orbit) in S.items():
        z = U.load(i)
        w = (z["te"] >= lo) & (z["te"] < hi)
        if w.sum() > 0.7 * 7 * 96 and np.isfinite(z["x"][w]).mean() > 0.7 and np.isfinite(z["m"][w]).mean() > 0.7:
            use.append((k, orbit, z))
    if only:
        use = [u for u in use if u[0] in only]
    order = {"LEO": 0, "HEO": 1, "Moon": 2, "L1": 3, "L2": 3}          # 궤도 높이 순
    use.sort(key=lambda u: order.get(u[1], 5))
    nr = (len(use) + 1) // 2
    fig = plt.figure(figsize=(5.9, 1.24 * nr + 0.45))
    Hh = fig.get_figheight()
    L, W, G = 0.115, 0.32, 0.16
    top_h, lane_h, gap = 0.62 / Hh, 0.21 / Hh, 0.36 / Hh   # 범례는 그림 위쪽에
    rows = []
    for j, (k, orbit, z) in enumerate(use):
        col, r = j // nr, j % nr
        x0 = L + col * (W + G)
        yb = 1 - 0.62 / Hh - (r + 1) * (top_h + lane_h + gap) + gap
        axl = fig.add_axes([x0, yb, W, lane_h])
        ax = fig.add_axes([x0, yb + lane_h + 0.03 / Hh, W, top_h], sharex=axl)
        a, bb = v4_alerts(k, len(z["te"]))          # 원고 Supplement 그림 = C 코어 v4 실행
        w = (z["te"] >= lo) & (z["te"] < hi)
        t = pd.to_datetime(z["te"][w], unit="ms")
        ax.plot(t, z["x"][w], color=F5.RAW, lw=0.45)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=3))
        ax.tick_params(axis="y", labelsize=10)
        f1 = v4_f1(k)
        ax.set_title(f"{k} · {NAME_ORBIT.get(orbit, orbit)}" + (f" · F1 {f1:.2f}" if f1 is not None else ""), fontsize=12, loc="left", pad=3)
        begins = [int(v) for v in z["refs"].onset_ms.to_numpy() if lo <= v < hi]
        starts = z["te"][a]
        verdict = []
        for bgn in begins:
            for x_ in (ax, axl):
                x_.axvspan(pd.to_datetime(bgn - 24 * H, unit="ms"), pd.to_datetime(bgn + 24 * H, unit="ms"), color=F5.PINK, lw=0, zorder=0)
            ax.axvline(pd.to_datetime(bgn, unit="ms"), color=F5.NOAA, lw=1.0, ls="--")
            verdict.append("TP" if np.any(np.abs(starts - bgn) <= 24 * H) else "FN")
        for s_, e_ in zip(a, bb):
            ts, tn = z["te"][s_], z["te"][min(e_, len(z["te"]) - 1)]
            if tn < lo or ts > hi:
                continue
            p0, p1 = pd.to_datetime(max(ts, lo), unit="ms"), pd.to_datetime(min(tn, hi), unit="ms")
            axl.add_patch(Rectangle((mdates.date2num(p0), -0.32), mdates.date2num(p1) - mdates.date2num(p0), 0.64,
                                    fc=st.FILL["rule"], ec=st.EDGE["rule"], lw=0.8))
            rows.append(dict(set=k, alert_start=pd.to_datetime(ts, unit="ms"), alert_end=pd.to_datetime(tn, unit="ms")))
        txt = " ".join(verdict)
        axl.text(1.015, 0, txt, va="center", ha="left", fontsize=11.5, fontweight="bold",
                 color=F5.ACC if "FN" in verdict else F5.TEXT, transform=axl.get_yaxis_transform())
        axl.set_ylim(-0.6, 0.6)
        axl.set_yticks([0])
        axl.set_yticklabels(["Rule"] if col == 0 else [], fontsize=10.5)
        axl.spines["left"].set_visible(False)
        axl.tick_params(axis="y", length=0)
        axl.tick_params(axis="x", labelsize=10.5)
        axl.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        axl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axl.set_xlim(pd.to_datetime(lo, unit="ms"), pd.to_datetime(hi, unit="ms"))
        plt.setp(ax.get_xticklabels(), visible=False)
        if r != nr - 1 and j != len(use) - 1:                 # 열의 마지막 패널에만 날짜
            plt.setp(axl.get_xticklabels(), visible=False)
        rows.append(dict(set=k, verdict=txt))
    fig.text(0.01, 0.55, "15-min count rate (log)", rotation=90, va="center", fontsize=11.5)
    h = [Line2D([], [], color=F5.NOAA, ls="--", lw=1.0, label="NOAA begin"), Patch(fc=F5.PINK, ec=F5.PINKL, lw=0.8, label="begin ± 24 h"),
         Patch(fc=st.FILL["rule"], ec=st.EDGE["rule"], lw=0.8, label="Rule recipe alert")]
    st.legend(fig, C(), handles=h, loc="upper left", bbox_to_anchor=(0.005, 0.998), ncol=3, fontsize=11, columnspacing=1.0,
              handletextpad=0.4)
    fig.savefig(out, dpi=300)
    pd.DataFrame(rows).to_csv(Path(out).with_suffix(".csv"), index=False)
    print("saved", out, [u[0] for u in use])


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        scan()
    elif sys.argv[1] == "plot7":
        plot7(sys.argv[2], sys.argv[3], sys.argv[4].split(",") if len(sys.argv) > 4 else None)
    else:
        plot(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else str(U.OUT / f"poster_multi_{sys.argv[2]}.png"))
