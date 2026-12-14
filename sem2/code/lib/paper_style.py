"""Shared figure style (fonts, sizes, colours, legend, save rules) for the manuscript figures (kind "paper") and their large-type variant (kind "talk"); a design choice, not a journal rule.

Paper: Arial; panel title 10.5, axis label 9.5, tick 8.5, legend 8, annotation 8, panel letter 11 bold (pt at final size).
       Width = elsarticle preprint 12pt \\textwidth = 390 pt (measured) = 137.6 mm; figures are saved WITHOUT tight bbox so the
       PDF MediaBox equals the declared size and the figure is inserted at 100 %.
Talk:  Arial; panel title 18, axis 16, tick 14, legend 14, annotation 14, letter 18 bold (large type for full-screen viewing).
Methods: fixed order rule -> TCN -> gated, Seaborn-pastel fills with darker edges, distinct markers.
Legend: framed (#BFC4C9), white, no shadow, fancybox False.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["svg.hashsalt"] = "acta"     # SVG 안 ID 가 실행마다 바뀌지 않게(다시 돌려도 같은 파일)

PT = 1 / 72
TEXTWIDTH_IN = 390 * PT                       # 5.417 in, measured from elsarticle preprint 12pt

METHODS = ["rule", "tcn", "gated"]
NAME = {"rule": "Rule", "tcn": "TCN", "gated": "Rule-gated TCN"}   # 표·그림에서는 'Always-on' 을 붙이지 않고 TCN 이라고만 쓴다
SHORT = {"rule": "Rule", "tcn": "TCN", "gated": "Gated"}
FILL = {"rule": "#CFCFCF", "tcn": "#A1C9F4", "gated": "#FF9F9B"}
EDGE = {"rule": "#6B7077", "tcn": "#628AA6", "gated": "#B16E74"}
MARK = {"rule": "s", "tcn": "o", "gated": "D"}

TEXT = "#252525"
RAW = "#575C62"
BG_LINE = "#8C9096"          # neutral grey dashed background
EVENT_FILL = "#EEEEEE"
EVENT_EDGE = "#B5B9BE"
GRID = "#E3E5E8"
LEG_EDGE = "#BFC4C9"
SUBTLE = "#62666B"
SUBTLE_TEXT = "#4A4E53"      # 그림 1·7 상자 안 회색 보조 글: SUBTLE 보다 한 단계 진하게(선·테두리는 SUBTLE 그대로)


class Ctx:
    def __init__(self, kind):
        self.kind = kind
        if kind == "paper":
            self.title, self.axis, self.tick, self.legend, self.annot, self.letter = 10.5, 9.5, 8.5, 8, 8, 11
            self.lw, self.ci, self.ms, self.medge, self.spine, self.leg_lw = 1.3, 0.9, 4.2, 0.6, 0.7, 0.6
            self.dpi = 300
        else:
            self.title, self.axis, self.tick, self.legend, self.annot, self.letter = 18, 16, 14, 14, 14, 18
            self.lw, self.ci, self.ms, self.medge, self.spine, self.leg_lw = 1.8, 1.4, 5.5, 0.8, 0.9, 0.8
            self.dpi = 200


def apply(ctx):
    plt.rcParams.update({
        "font.family": "Arial", "font.size": ctx.tick, "axes.titlesize": ctx.title, "axes.labelsize": ctx.axis,
        "xtick.labelsize": ctx.tick, "ytick.labelsize": ctx.tick, "legend.fontsize": ctx.legend,
        "axes.linewidth": ctx.spine, "xtick.major.width": ctx.spine, "ytick.major.width": ctx.spine,
        "xtick.major.size": 3 if ctx.kind == "paper" else 5, "ytick.major.size": 3 if ctx.kind == "paper" else 5,
        "lines.linewidth": ctx.lw, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT,
        "legend.frameon": True, "legend.fancybox": False, "legend.framealpha": 1.0, "legend.facecolor": "white",
        "legend.edgecolor": LEG_EDGE, "legend.shadow": False, "legend.borderpad": 0.4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": True,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "axes.titlelocation": "left", "axes.titlepad": 4,
    })


def legend(ax_or_fig, ctx, *args, **kw):
    lg = ax_or_fig.legend(*args, **kw)
    lg.get_frame().set_linewidth(ctx.leg_lw)
    return lg


def letter(ax, s, ctx, title=None, x=-0.10, y=1.0):
    """Panel letter (bold) and optional panel title on the same baseline, top left."""
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=ctx.letter, fontweight="bold")
    if title:                            # fixed gap in points, so it does not depend on the panel width
        from matplotlib.transforms import offset_copy
        tr = offset_copy(ax.transAxes, fig=ax.figure, x=ctx.letter * 1.05, y=0, units="points")
        ax.text(x, y, title, transform=tr, ha="left", va="bottom", fontsize=ctx.title)


def save(fig, out: Path, name: str, ctx):
    out.mkdir(parents=True, exist_ok=True)
    fmts = ("pdf", "svg", "png") if ctx.kind == "paper" else ("png", "svg")
    for f in fmts:
        md = {"Date": None} if f == "svg" else ({"CreationDate": None, "ModDate": None} if f == "pdf" else {})   # 파일에 생성 날짜를 넣지 않는다(다시 돌려도 같은 파일)
        fig.savefig(out / f"{name}.{f}", dpi=ctx.dpi, metadata=md)   # no tight bbox: MediaBox == declared size
    plt.close(fig)
