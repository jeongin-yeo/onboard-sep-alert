"""Redraw the scoring-example figure (match_all) with code/7_paper/13_deck_figures.py and save figs/deck_scoring.png/.pdf.
13_deck_figures 의 함수(check_gated, match_all_deck) 그대로 그린다. 그 파일의 paper() 는 부르지 않는다.
결과 PDF 를 500 dpi(인쇄 폭 기준) PNG 로 바꿔 manuscript/figs/deck_scoring.png 를 바꾼다(있던 PNG 는 figs/_old/ 로 옮긴다).
Usage (from sem2/): python outputs/paper/manuscript/build/fig3_scoring_example.py"""
import importlib.util
import shutil
import sys
from pathlib import Path

EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
spec = importlib.util.spec_from_file_location("deck", EW / "sem2/code/7_paper/13_deck_figures.py")
M = importlib.util.module_from_spec(spec)
sys.argv = ["deck"]
spec.loader.exec_module(M)
M.check_gated()
M.F5.EXTS = ("png", "pdf")
M.match_all_deck()
pdf = M.OUT / "match_all.pdf"
print("drew", pdf)

import pymupdf as fitz  # noqa: E402

A = EW / "sem2/outputs/paper/manuscript/figs"
(A / "_old").mkdir(exist_ok=True)
old = A / "deck_scoring.png"
if old.exists():
    shutil.move(str(old), str(A / "_old" / "deck_scoring_before_1205.png"))
d = fitz.open(str(pdf))
w_in = d[0].rect.width / 72
target_in = 7.25                                   # 인쇄 폭(2단 \textwidth 7.22 in 이상)으로 잡아 500 dpi
zoom = 500 * target_in / w_in / 72
pix = d[0].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
pix.set_dpi(500, 500)
pix.save(str(old))
print("png", pix.width, pix.height, "page width in", round(w_in, 2))
shutil.copy2(pdf, A / "deck_scoring.pdf")
