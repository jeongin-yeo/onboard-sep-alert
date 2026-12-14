"""Redraw the false-alarm figure (three kinds of false alarm) with fa_deck of code/7_paper/13_deck_figures.py and save figs/deck_fa.png/.pdf.
13_deck_figures.fa_deck 그대로 — 같은 구간·같은 경보·같은 판정, 배치와 글씨만 다름.
배치(--layout): row3(기본) = 세 사례를 한 줄에 나란히, stack = 세 사례를 위아래로 쌓고 판정은 막대 안에.
2단 글 폭(7.22 in)을 인쇄 크기로 그림(fs 0.78 → 제목 8.6 pt, 줄 이름·축 이름 8.2 pt, 눈금·범례 7.4 pt, 판정 7.8 pt;
Elsevier 기준 인쇄 7 pt 이상). 원고에서는 \\textwidth(2단: 글 폭 figure*). PNG 는 7.25 in 폭 기준 500 dpi.
Usage (from sem2/): python outputs/paper/manuscript/build/fig7_false_alarms.py [--layout row3|stack] [--trial 폴더]
  (--trial: figs 는 건드리지 않고 그 폴더에만 쓴다)
figs 를 바꿀 때는 그 전의 deck_fa.png·pdf 를 figs/_old/ 에 한 번 복사해 둔다.
"""
import importlib.util
import shutil
import sys
from pathlib import Path

EW = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
trial = Path(sys.argv[sys.argv.index("--trial") + 1]) if "--trial" in sys.argv else None
# 기본 row3(세 사례 나란히, 높이는 stack 의 약 40 %). 세로로 쌓은 판은 --layout stack
LAYOUT = sys.argv[sys.argv.index("--layout") + 1] if "--layout" in sys.argv else "row3"
spec = importlib.util.spec_from_file_location("deck", EW / "sem2/code/7_paper/13_deck_figures.py")
M = importlib.util.module_from_spec(spec)
sys.argv = ["deck"]
spec.loader.exec_module(M)
M.check_gated()
cores = M.ops()
M.fa_deck(cores, name="fa_paper_v", fs=0.78, exts=("pdf",), legend="top", layout=LAYOUT)
pdf = M.OUT / "fa_paper_v.pdf"

import pymupdf as fitz  # noqa: E402

A = EW / "sem2/outputs/paper/manuscript/figs"
dst = trial or A
dst.mkdir(parents=True, exist_ok=True)
if trial is None:
    old = A / "_old"
    for ext in ("png", "pdf"):
        o = old / (f"deck_fa_stack_1211.{ext}" if LAYOUT == "row3" else f"deck_fa_row_1211.{ext}")
        if not o.exists():
            shutil.copy2(A / f"deck_fa.{ext}", o)
d = fitz.open(str(pdf))
w_in = d[0].rect.width / 72
zoom = 500 * 7.25 / w_in / 72
pix = d[0].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
pix.set_dpi(500, 500)
pix.save(str(dst / "deck_fa.png"))
shutil.copy2(pdf, dst / "deck_fa.pdf")
print("png", pix.width, pix.height, "page in", round(w_in, 2), "x", round(d[0].rect.height / 72, 2), "->", dst)
