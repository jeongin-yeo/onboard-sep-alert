"""Draws the cross-detector transfer figure (manuscript Table 6 as bars of event F1 for three detectors) from build/transfer_results.json.

원고 표 6(타 검출기 전이)을 그림으로, 원고 양식(code/lib/paper_style.py): 운용점마다 Metop-C 운용점 그대로(점선 테두리)와
2024 년 손라벨로 조정한 것(채운 막대), Rule 옆에 범용 Rule 레시피(NOAA SPE list 기준, 각 검출기 전체 기간)를 빗금 막대로.
값은 표 6 과 같은 outputs/paper/manuscript/build/transfer_results.json(build/make_transfer_results.py 가 만든다).
Usage (from sem2/): python code/7_paper/30_transfer_figure.py → outputs/paper/manuscript/figs/fig_transfer.{pdf,svg,png}
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ACTA = next(q for q in Path(__file__).resolve().parents if q.name == "sem2")
sys.path.insert(0, str(ACTA / "code/lib"))
import paper_style as st  # noqa: E402

V = json.loads((ACTA / "outputs/paper/manuscript/build/transfer_results.json").read_text(encoding="utf-8"))
OUT = ACTA / "outputs/paper/manuscript/figs"
DET = (("PROBA-1", "PROBA-1 SREM (LEO)"), ("CRaTER", "LRO CRaTER (Moon)"), ("GPS", "GPS CXD (MEO)"))


# 2단 글 폭(7.22 in) 그대로(배율 1) 그리고, 글씨는 다른 그림의 인쇄 크기(약 7–8.5 pt)에 맞춘다.
W2 = 522 / 72.27                                   # elsarticle 5p 글 폭(in)
FS = dict(title=8.5, sub=7.0, axis=8.0, tick=7.5, legend=7.5, value=6.5)


def main():
    ctx = st.Ctx("paper")
    ctx.title, ctx.axis, ctx.tick, ctx.legend, ctx.annot = FS["title"], FS["axis"], FS["tick"], FS["legend"], FS["value"]
    st.apply(ctx)
    fig = plt.figure(figsize=(W2, 2.55))
    W = 0.26
    for j, (s, lab) in enumerate(DET):
        ax = fig.add_axes([0.068 + 0.312 * j, 0.135, 0.292, 0.60])
        for i, m in enumerate(st.METHODS):
            r = V["rows"][s][m]
            bars = [("asis", r["asis"]["f1"]), ("tuned", r["tuned"]["f1"])] + ([("recipe", r["recipe"]["f1"])] if m == "rule" else [])
            x0 = i - (len(bars) - 1) * W / 2
            for w, (c, v) in enumerate(bars):
                x = x0 + w * W
                kw = dict(fc="white", ec=st.EDGE[m], lw=0.8)
                if c == "asis":
                    kw["ls"] = "--"
                elif c == "tuned":
                    kw["fc"] = st.FILL[m]
                else:
                    kw.update(hatch="//////")
                ax.bar(x, v, W * 0.92, **kw)
                ax.text(x, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=FS["value"], rotation=90,
                        fontweight="bold" if r[c].get("best") else "normal")
        ax.set_xticks(range(3))
        ax.set_xticklabels([st.NAME[m] if m != "gated" else "Rule-gated\nTCN" for m in st.METHODS])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, 2.45)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([0, 0.5, 1.0])
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Event F1")
        e = V["events"][s]
        ax.set_title(lab, pad=15, fontsize=FS["title"])
        ax.text(0, 1.02, f"tuned on {e['tune']} events (2024), tested on {e['test']}", transform=ax.transAxes, fontsize=FS["sub"],
                color=st.SUBTLE_TEXT, va="bottom")
    st.legend(fig, ctx, handles=[Patch(fc="white", ec=st.EDGE["rule"], lw=0.8, ls="--", label="Metop-C operating point as is"),
                                 Patch(fc=st.FILL["rule"], ec=st.EDGE["rule"], lw=0.8, label="tuned on 2024 (hand labels)"),
                                 Patch(fc="white", ec=st.EDGE["rule"], lw=0.8, hatch="//////", label="default Rule settings (NOAA SPE list, whole period)")],
              loc="upper left", bbox_to_anchor=(0.07, 1.0), ncol=3, fontsize=FS["legend"], handlelength=1.5, columnspacing=0.9, borderpad=0.3)
    st.save(fig, OUT, "fig_transfer", ctx)
    print("fig_transfer →", OUT)


if __name__ == "__main__":
    main()
