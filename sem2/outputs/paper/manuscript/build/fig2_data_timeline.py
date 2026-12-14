"""Redraw Fig. 2 (data timeline) with deck_figs_base.data_timeline and save it as figs/deck_data.png (500 dpi) and .pdf.
그림은 deck_figs_base.data_timeline 그대로(범례는 약어 'NOAA begin', 행 이름은 'NOAA SPE list').
출력만 임시 폴더로 돌려 그린 뒤, PDF 를 fig3_scoring_example·fig7_false_alarms 와 같은 500 dpi(인쇄 폭 7.25 in) PNG 로 바꿔
manuscript/figs/deck_data.png·.pdf 를 바꾼다. deck_figs_base 의 원래 출력 폴더와 source_data 는 건드리지 않는다.
Usage (from sem2/): python outputs/paper/manuscript/build/fig2_data_timeline.py"""
import shutil
import sys
import tempfile
from pathlib import Path

EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
sys.path.insert(0, str(EW / "sem2/code/lib"))
import deck_figs_base as F5  # noqa: E402
import pymupdf as fitz  # noqa: E402

A = EW / "sem2/outputs/paper/manuscript/figs"
tmp = Path(tempfile.mkdtemp(prefix="fig_data_"))
F5.OUT, F5.SRC, F5.EXTS = tmp, tmp / "source", ("pdf",)
F5.data_timeline()
pdf = tmp / "data_timeline.pdf"
d = fitz.open(str(pdf))
w_in = d[0].rect.width / 72
zoom = 500 * 7.25 / w_in / 72                       # 2단 글 폭 7.22 in 이상에서 500 dpi
pix = d[0].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
pix.set_dpi(500, 500)
pix.save(str(A / "deck_data.png"))
d.close()
shutil.copy2(pdf, A / "deck_data.pdf")
print("deck_data.png", pix.width, pix.height, "page width in", round(w_in, 2), "<-", pdf)
