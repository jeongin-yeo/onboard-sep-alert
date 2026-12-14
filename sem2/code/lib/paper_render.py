"""Render the table parts written by code/7_paper/02_tables_metopc.py (tables_spec.json) as standalone LaTeX images (PNG and cropped PDF).
Same text and font as in the paper tables.
Usage (from sem2/, needs pymupdf and tools/tectonic): python code/lib/paper_render.py
Outputs outputs/paper/tables_figs/tables/png/<name>.png (400 dpi) and <name>_crop.pdf (vector). Besides the paper parts, the tables in
SPLITS (T2, S4) are also written as two continued parts (<name>s1, <name>s2) with the same rows and header, because the full table is
too tall to show on one page at a readable size.
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import subprocess
from pathlib import Path

HERE = (_EW / "sem2/outputs/paper/tables_figs")
OUT = HERE / "tables"
TECTONIC = (_EW / "tools/tectonic/tectonic.exe")

STANDALONE = r"""\documentclass[12pt]{article}
\usepackage[paperwidth=430pt,paperheight=900pt,margin=20pt]{geometry}
\usepackage{amsmath,amssymb,booktabs,array}
\pagestyle{empty}
\begin{document}
\noindent\begin{minipage}{390pt}
\small
{\normalsize %CAPTION%}\par\smallskip
%BODY%
\end{minipage}
\end{document}
"""
REFS = [(r"\ref{tab:ablation}", "4"), (r"\ref{tab:main}", "3"), (r"Section~\ref{sec:labels}", "Section 2.3"),
        (r"Tables 2 and 5", "Tables 2 and 5")]


SPLITS = {"T2": 4, "S4": 8}                          # rows (tabular lines) in the first continued part


def full_width(p):
    """Same rule as full_width in code/7_paper/02_tables_metopc.py (kept here because this script runs without pandas)."""
    out, wide = [], False
    for l in p:
        if l.startswith(r"\begin{tabular}{@{}") and "p{" not in l:
            l, wide = l.replace(r"\begin{tabular}{@{}", r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}", 1), True
        elif l == r"\end{tabular}" and wide:
            l, wide = r"\end{tabular*}", False
        out.append(l)
    return out


def split_rows(p, cut):
    """Two continued parts of one tabular: header + rows[:cut] (no footnote), header + rows[cut:] + footnote."""
    i0 = p.index(r"\midrule") + 1
    i1 = p.index(r"\bottomrule")
    head, rows, tail = p[:i0], p[i0:i1], p[i1:]
    foot = [l for l in tail if l.startswith(r"\par")]
    end = [l for l in tail if not l.startswith(r"\par")]
    return [("s1", head + rows[:cut] + end), ("s2", head + rows[cut:] + end + foot)]


def compile_crop(name, capt, body, pdir):
    import pymupdf
    for a, b in REFS:
        body = body.replace(a, b)
    f = pdir / f"{name}.tex"
    f.write_text(STANDALONE.replace("%CAPTION%", capt).replace("%BODY%", body), encoding="utf-8")
    r = subprocess.run([str(TECTONIC), "-X", "compile", f.name], cwd=pdir, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"tectonic failed for {name}:\n{r.stderr[-2000:]}")
    doc = pymupdf.open(pdir / f"{name}.pdf")
    pg = doc[0]
    bb = None
    for b_ in pg.get_text("blocks"):
        rr = pymupdf.Rect(b_[:4])
        bb = rr if bb is None else bb | rr
    for dr in pg.get_drawings():
        bb = bb | dr["rect"]
    clip = pymupdf.Rect(bb.x0 - 4, bb.y0 - 4, bb.x1 + 4, bb.y1 + 4) & pg.rect
    pg.get_pixmap(dpi=400, clip=clip).save(pdir / f"{name}.png")
    out = pymupdf.open()
    np_ = out.new_page(width=clip.width, height=clip.height)
    np_.show_pdf_page(np_.rect, doc, 0, clip=clip)        # vector crop
    out.save(pdir / f"{name}_crop.pdf")
    out.close()
    doc.close()
    f.unlink()
    (pdir / f"{name}.pdf").unlink()
    print("table", name, flush=True)


def render(tables, numbers):
    pdir = OUT / "png"
    pdir.mkdir(exist_ok=True)
    for key, (cap, lab, parts) in tables.items():
        n = numbers[key]
        for pid, p in parts:
            p = full_width(p)
            capt = rf"Table {n}{(' (' + pid + ')') if pid else ''}. {cap}" if pid in ("", "a") else rf"Table {n} ({pid}), continued."
            compile_crop(f"{key}{pid}", capt, "\n".join(l for l in p if l != r"\par\medskip"), pdir)
        if key in SPLITS:                                 # two continued parts, same rows
            (_, p), = parts
            for sid, q in split_rows(full_width(p), SPLITS[key]):
                capt = rf"Table {n}. {cap} (1 of 2)" if sid == "s1" else rf"Table {n}, continued (2 of 2)."
                compile_crop(f"{key}{sid}", capt, "\n".join(q), pdir)


if __name__ == "__main__":
    NUM = {"T1": 1, "T2": 2, "T3": 3, "T4": 4, "T5": 5, "S1": "S1", "S2": "S2", "S3": "S3", "S4": "S4"}
    spec = json.loads((OUT / "tables_spec.json").read_text(encoding="utf-8"))
    render({k: tuple(v) for k, v in spec.items()}, NUM)
