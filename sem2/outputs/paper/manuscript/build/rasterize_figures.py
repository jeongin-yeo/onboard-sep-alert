"""Re-rasterize the PNGs of three figures (deck_data, deck_scoring, deck_fa) from their PDFs in figs/ at 500 dpi.
2단 글 폭(522 pt = 7.22 in)에서 500 dpi 이상이 되도록 인쇄 폭 7.25 in 기준 500 dpi(3625 px)로 만든다. 그림 내용은 그대로(다시 그리지 않음).
fig2_data_timeline·fig3_scoring_example·fig7_false_alarms 도 같은 폭을 쓴다.
Usage (from sem2/): python outputs/paper/manuscript/build/rasterize_figures.py"""
from pathlib import Path

import pymupdf as fitz

FIGS = Path(__file__).resolve().parents[1] / "figs"
for name in ("deck_data", "deck_scoring", "deck_fa"):
    d = fitz.open(str(FIGS / f"{name}.pdf"))
    w_in = d[0].rect.width / 72
    pix = d[0].get_pixmap(matrix=fitz.Matrix(500 * 7.25 / w_in / 72, 500 * 7.25 / w_in / 72))
    pix.set_dpi(500, 500)
    pix.save(str(FIGS / f"{name}.png"))
    d.close()
    print(name, pix.width, pix.height)
