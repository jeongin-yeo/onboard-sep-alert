"""Draws the Supplement channel-selection figure: development F1 of the rule selected separately for each of the 22 SEM-2 MEPED channels.

Supplement 그림(채널 선택): 원고와 같은 배경(직전 UTC 하루 log 중앙값·MAD)과 k-of-N 지속 조건으로 — results/kofn_channel_1211/selected.csv
(code/lib/kofn_rule.py run channels → report_channels: 원고 Rule 의 k-of-N 격자 k × T × q, 해제 Te × qe 를 채널마다). 채점 = 개발 5기 합산.
막대는 NOAA SPE list 기준(basis catalogue), 손라벨 기준(basis hand)은 그리지 않고 숫자만 출력한다(본문 글에 쓰는 값).
omni_p6 격자는 results/kofn_1030/grid_15min 과 같은 행이 모두 같다(최대 차 0).
Usage (from sem2/): python code/7_paper/31_channel_figure.py → outputs/paper/manuscript/figs/figS6_channels.{pdf,svg,png}, 숫자 출력
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ACTA = next(q for q in Path(__file__).resolve().parents if q.name == "sem2")
sys.path.insert(0, str(ACTA / "code/lib"))
import paper_style as st  # noqa: E402

SRC = ACTA / "results/kofn_channel_1211/selected.csv"
OUT = ACTA / "outputs/paper/manuscript/figs"


def nm(ch):
    if ch.startswith("omni"):
        return "omni " + ch.split("_")[1].upper()
    _, tel, c = ch.split("_")
    return f"{c.upper()} {tel[3:]}°"


def main():
    d = pd.read_csv(SRC)
    c = d[d.basis == "catalogue"].sort_values("dev_c_f1", ascending=False).reset_index(drop=True)
    h = d[d.basis == "hand"].sort_values("dev_h_f1", ascending=False).reset_index(drop=True)
    assert len(c) == len(h) == 22 and c.channel[0] == h.channel[0] == "omni_p6"
    ctx = st.Ctx("paper")
    st.apply(ctx)
    fig, ax = plt.subplots(figsize=(st.TEXTWIDTH_IN, 2.6))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95, bottom=0.3)
    p6 = c.channel == "omni_p6"
    ax.bar(range(len(c)), c.dev_c_f1, 0.7, color=["#FF9F9B" if x else "#CFCFCF" for x in p6], ec=["#B16E74" if x else "#6B7077" for x in p6], lw=0.5)
    ax.set_xticks(range(len(c)))
    ax.set_xticklabels(c.channel.map(nm), rotation=60, ha="right")
    ax.set_ylabel("Event F1 (development,\nNOAA SPE list)")
    ax.set_ylim(0, 1)
    st.save(fig, OUT, "figS6_channels", ctx)
    val = {"catalogue": {r.channel: round(r.dev_c_f1, 3) for r in c.head(3).itertuples()},
           "hand": {r.channel: round(r.dev_h_f1, 3) for r in h.head(3).itertuples()}}
    print(json.dumps(val))


if __name__ == "__main__":
    main()
