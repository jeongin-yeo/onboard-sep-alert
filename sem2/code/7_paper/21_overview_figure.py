"""Draws manuscript Figure 1, the overview of the experimental framework (data and labeling, detection algorithms, onboard hardware testbeds, cross-detector transfer).

그림 1 = 전체 실험 흐름도(서론 끝, 'Overview of the experimental framework').
모양은 fig_pipelines(07_figures.py)·fig_fsw(11_fsw_figure.py)와 같다: 흰 바탕에 얇은 실선 패널 틀과 (a)–(d) 패널 제목,
상자·글자 크기·화살표·색은 paper_style 값(Arial, 상자 8 pt·부제 7 pt, 테두리 SUBTLE 또는 EDGE 0.7 pt, 모서리 0.04, 화살표 -|> mutation 7).
(a) 는 '자료·라벨' 이므로 실제 Metop-C omni P6 15분 계수율(WIN 구간, 궤도 스파이크가 보임)과 손라벨 사건 음영만 그린다
  (임계선 = 배경 추정은 (b) 의 내용이라 넣지 않음). x 축은 날짜 눈금 없이 축 이름만(Time, Count rate), 음영 설명은 캡션에,
  플롯 제목은 플롯 밖 위. 회색 보조 글(부제·Stage·1-year fine-tuning)은 SUBTLE_TEXT.
글 = 원고 숫자 그대로(2장: 168·62 사건, Grouped 5-Fold, 4.1절: 판정 100 % 일치, 5.2절: 17개 검출기·손라벨 셋).
설계 폭 = TEXTWIDTH_IN / 0.66 을 \\textwidth 에(fig_fsw 와 같은 글자 크기).
Usage (from sem2/): python code/7_paper/21_overview_figure.py  → outputs/paper/manuscript/figs/fig_overview.{pdf,png}
"""
import sys
from pathlib import Path

_EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    sys.path.insert(0, str(_d))
import pandas as pd  # noqa: E402
import paper_style as S  # noqa: E402
import poes_io  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = _EW / "sem2/outputs/paper/manuscript/figs"
# 패널 사이 화살표는 그리지 않는다(위 띠 높이 TOPB = 0). (b)·(c) 안은 세로 화살표 하나씩으로 잇는다
# (위 상자 → 나란한 상자 묶음 → 아래 상자), 상자 폭은 (a)·(d) 와 같게.
# (c) 제목 = 'Onboard hardware testbeds'(원고 용어), (d) = 5장(전이), '17 particle detectors'·'Default Rule settings'.
HP, TOPB = 2.78, 0.0                         # 패널 높이, 위 갈래 화살표 띠(없음)
W, H = S.TEXTWIDTH_IN / 0.66, HP + TOPB      # 설계 크기(in), 본문에는 \textwidth 로(0.66 배) — fig_fsw 와 같은 비율
WIN = ("2024-06-06", "2024-06-09")          # (a) 미니 플롯: Metop-C 6–9일(나흘), 손라벨 사건 36(2024-06-07 19:03 시작)
EVENT = ("2024-06-07 19:03", "2024-06-10 00:00")
SEC = False                                 # 패널마다 원고 절 번호를 적을지(패널이 여러 절에 걸치므로 끄고, 절 번호는 캡션에만)


def series():
    """Metop-C omni P6 15분 평균(WIN 나흘)."""
    a = poes_io.load_agg("metop03", "omni_p6")["mean"]
    a.index = a.index.tz_convert(None)
    end = pd.Timestamp(WIN[1]) + pd.Timedelta("1D")                    # 마지막 날 끝까지
    return a[(a.index >= pd.Timestamp(WIN[0])) & (a.index < end)]


def main():
    ctx = S.Ctx("paper")
    S.apply(ctx)
    fs, fs2, lw = ctx.annot, ctx.annot - 1, ctx.spine
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, w, h, title, *subs, key=None):
        fc, ec = (S.FILL[key], S.EDGE[key]) if key else ("white", S.SUBTLE)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=lw))
        ty = y + h / 2 + 0.0625 * len(subs)
        ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=fs, color=S.TEXT)
        for k, t in enumerate(subs):
            ax.text(x + w / 2, ty - (k + 1) * 0.125, t, ha="center", va="center", fontsize=fs2, color=S.SUBTLE_TEXT)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=lw, color=S.SUBTLE, shrinkA=0, shrinkB=0,
                                                                      mutation_scale=7))

    GI = 0.06                                                         # 묶음 안쪽 여백

    def group(x, y, w, h):
        """나란한 상자 묶음 바탕(옅은 회색, 테두리 없음)."""
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc="#F1F1F1", ec="none", lw=0, zorder=0))

    def line(xs, ys):
        ax.plot(xs, ys, color=S.SUBTLE, lw=lw, solid_capstyle="butt")

    def bus(xb, y_from, targets, side):
        """세로 줄 xb 에서 갈라지는(side='in') 또는 모이는(side='out') 병렬 화살표. targets = [(상자 가장자리 x, y)]."""
        ys = [y for _, y in targets]
        line([xb, xb], [y_from, min(ys)] if side == "in" else [max(ys), y_from])
        for xe, y in targets:
            if side == "in":
                arrow(xb, y, xe, y)
            else:
                line([xe, xb], [y, y])

    GAP, M = 0.2, 0.02
    PW = (W - 2 * M - 3 * GAP) / 4
    xs = [M + i * (PW + GAP) for i in range(4)]
    # 패널 제목은 한 줄(둘째 줄 t2 는 None): 한 줄 폭 (c) 1.64·(d) 1.41 in < 칸 안 1.75 in(8 pt 굵게)
    TITLES = [("(a) Data and labeling", None, "Sec. 2"), ("(b) Detection algorithms", None, "Sec. 3"),
              ("(c) Onboard hardware testbeds", None, "Sec. 4"), ("(d) Transfer to other detectors", None, "Sec. 5")]
    for i, (x0, (t1, t2, sec)) in enumerate(zip(xs, TITLES)):
        ax.add_patch(FancyBboxPatch((x0, 0.03), PW, HP - 0.06, boxstyle="round,pad=0,rounding_size=0.05", fc="none", ec=S.LEG_EDGE, lw=lw))
        ax.text(x0 + 0.08, HP - 0.08, t1, ha="left", va="top", fontsize=fs, fontweight="bold", color=S.TEXT)
        if t2:
            ax.text(x0 + 0.08, HP - 0.08 - 0.15, t2, ha="left", va="top", fontsize=fs, fontweight="bold", color=S.TEXT)
        ax.text(x0 + PW - 0.08, HP - 0.08 - (0.15 if t2 else 0), sec if SEC else "", ha="right", va="top", fontsize=fs2, color=S.SUBTLE_TEXT)
    top = HP - 0.5                                                   # 내용 위 끝(패널 제목 아래)
    bx = [x0 + 0.1 for x0 in xs]                                     # 상자 왼쪽((a)·(d) 와 같은 폭)
    bw = PW - 0.2

    # (a) 자료·라벨: 미니 시계열 + 개발/시험 분할
    x0 = xs[0]
    x = series()
    # 플롯 제목은 플롯 밖 위 — 한 줄은 칸(1.89 in)을 넘어 두 줄, (a) 패널 제목 아래 빈 자리부터
    ax.text(x0 + PW / 2, HP - 0.3, "SEM-2 MEPED omni P6 (≥16 MeV)" + chr(10) + "count rate", ha="center", va="top", fontsize=fs2,
            color=S.SUBTLE_TEXT, linespacing=1.15)
    ia = fig.add_axes([(x0 + 0.42) / W, 1.4 / H, (PW - 0.54) / W, (HP - 0.62 - 1.4) / H])
    ia.axvspan(pd.Timestamp(EVENT[0]), pd.Timestamp(EVENT[1]), color=S.EVENT_FILL, lw=0, zorder=0)
    ia.semilogy(x.index, x.values, color=S.RAW, lw=0.5, zorder=2)
    ia.set_xlim(pd.Timestamp(WIN[0]), pd.Timestamp(WIN[1]) + pd.Timedelta("1D"))
    ia.set_ylim(0.15, float(x.max()) * 1.6)                           # 플롯 안에 글자가 없으므로 위 여백은 작게
    ia.set_yticks([1, 100])
    ia.set_yticklabels(["$10^0$", "$10^2$"])
    ia.minorticks_off()
    ia.set_xticks([])                                                 # 날짜 눈금 없이 축 이름만
    ia.set_xlabel("Time", fontsize=fs2, labelpad=2, color=S.TEXT)
    ia.set_ylabel("Count rate", fontsize=fs2, labelpad=1.5, color=S.TEXT)
    ia.tick_params(labelsize=fs2, length=2, pad=1.5, width=lw)
    for sp in ia.spines.values():
        sp.set_linewidth(lw)
    box(x0 + 0.1, 0.66, PW - 0.2, 0.44, "Development: 5 spacecraft", "2013–2018, 168 events", "Grouped 5-Fold cross-validation")
    box(x0 + 0.1, 0.12, PW - 0.2, 0.44, "Test: Metop-C", "2019–2026, 62 events", "not used for tuning or training")  # 장비 이름(SEM-2)은 플롯 제목에

    # (b) 탐지 알고리즘: 공통 배경 → 세 알고리즘(병렬) → 사건 단위 지표
    x0 = xs[1]
    mid = bx[1] + bw / 2
    box(bx[1], top - 0.4, bw, 0.4, "Daily background $m$, $s$", "common search grid")
    arrow(mid, top - 0.4, mid, 1.72)
    group(bx[1], 0.66, bw, 1.06)                                     # 세 알고리즘 묶음(화살표가 한 상자가 아니라 묶음으로)
    ys = [1.53, 1.19, 0.85]                                          # 세 알고리즘(나란히, 0.06 간격)
    for y, (key, sub) in zip(ys, (("rule", "threshold, every tick"), ("tcn", "5,618 parameters"), ("gated", "Rule gate, then TCN"))):
        box(bx[1] + GI, y - 0.14, bw - 2 * GI, 0.28, S.NAME[key], sub, key=key)
    arrow(mid, 0.66, mid, 0.44)
    box(bx[1], 0.12, bw, 0.32, "Detection performance", "F1, POD, FAR, TCN calls")

    # (c) 탑재 하드웨어: 같은 알고리즘 코어 → 두 플랫폼(병렬) → 측정 항목
    x0 = xs[2]
    mid = bx[2] + bw / 2
    box(bx[2], top - 0.4, bw, 0.4, "Identical algorithm cores", "100% identical decisions")
    arrow(mid, top - 0.4, mid, 1.72)
    group(bx[2], 0.88, bw, 0.84)                                     # 두 플랫폼 묶음
    ys = [1.50, 1.10]                                                # 두 플랫폼(나란히, 0.06 간격)
    box(bx[2] + GI, ys[0] - 0.17, bw - 2 * GI, 0.34, "Flight computer", "Pixhawk 6X, PX4, C99")
    box(bx[2] + GI, ys[1] - 0.17, bw - 2 * GI, 0.34, "AI co-processor", "Jetson Orin Nano, ROS 2")
    arrow(mid, 0.88, mid, 0.72)
    box(bx[2], 0.12, bw, 0.6, "Computing cost", "time, memory, CPU load,", "power, alert-to-action delay,", "control interference")

    # (d) 타 검출기 전이: 17개 입자 검출기 → (궤도군별) 기본 Rule 설정 / 손라벨 셋 → 1년 파인튜닝 → 단계적 배치
    x0 = xs[3]
    box(x0 + 0.1, top - 0.38, PW - 0.2, 0.38, "17 particle detectors", "NOAA SPE list as reference")
    arrow(x0 + PW / 2, top - 0.38, x0 + PW / 2, top - 0.5)
    box(x0 + 0.1, top - 0.98, PW - 0.2, 0.48, "Default Rule settings", "for orbits inside and", "outside the magnetosphere", key="rule")   # wording as in the main text
    box(x0 + 0.1, 0.8, PW - 0.2, 0.38, "3 hand-labeled detectors", "PROBA-1, LRO CRaTER, GPS")
    arrow(x0 + PW / 2, 0.8, x0 + PW / 2, 0.66)
    ax.text(x0 + PW / 2 + 0.05, 0.73, "1-year fine-tuning", ha="left", va="center", fontsize=fs2, color=S.SUBTLE_TEXT)
    ax.add_patch(FancyBboxPatch((x0 + 0.1, 0.12), PW - 0.2, 0.54, boxstyle="round,pad=0,rounding_size=0.04", fc="white", ec=S.SUBTLE, lw=lw))
    ax.text(x0 + PW / 2, 0.565, "Staged deployment", ha="center", va="center", fontsize=fs, color=S.TEXT)
    # 'Stage 1: Rule → Stage 2: Rule-gated TCN' — 한 줄로는 칸(1.69 in)을 넘어 단계 이름을 위, 알고리즘을 아래 두 줄로
    cw1, cw2, ch, cy = 0.5, 0.95, 0.28, 0.305
    c1 = x0 + 0.1 + (PW - 0.2 - cw1 - cw2 - 0.14) / 2
    for cx, cw, key, stage in ((c1, cw1, "rule", "Stage 1"), (c1 + cw1 + 0.14, cw2, "gated", "Stage 2")):
        ax.add_patch(FancyBboxPatch((cx, cy - ch / 2), cw, ch, boxstyle="round,pad=0,rounding_size=0.04", fc=S.FILL[key], ec=S.EDGE[key], lw=lw))
        ax.text(cx + cw / 2, cy + 0.06, stage, ha="center", va="center", fontsize=fs2, color=S.SUBTLE_TEXT)
        ax.text(cx + cw / 2, cy - 0.06, S.NAME[key], ha="center", va="center", fontsize=fs2, color=S.TEXT)
    arrow(c1 + cw1 + 0.01, cy, c1 + cw1 + 0.13, cy)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_overview.pdf")                     # bbox 안 자름(paper_style 규약: MediaBox = 설계 크기)
    fig.savefig(OUT / "fig_overview.png", dpi=300)
    print(OUT / "fig_overview.pdf", round(W, 2), H)


if __name__ == "__main__":
    main()
