"""Export Metop-C 2-s samples (omni_p6) to a binary file used by the host_core bench mode.

host_core bench 용 2초 표본 파일(층별 측정 L4): metop03 omni_p6, 기본 2024-05-01 ~ 2024-08-01(약 3.97 M 표본,
2024-05·06 SEP 포함 → Gated 의 TCN 호출도 생김). 형식은 check_core.py SAMPLE(t int64 ms, ifc int32, v float64)과 같다.
Usage (from sem2/): python code/mcu/core/export_bench_samples.py <out.bin> [start] [end]     (Jetson 에서도 같은 replay 로 만든다)
"""
import sys as _sys  # code/lib 를 찾게 한다. 경로는 저장소 뿌리(_EW) 기준
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
from pathlib import Path

import numpy as np

ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
import replay  # noqa: E402

SAMPLE = np.dtype([("t", "<i8"), ("ifc", "<i4"), ("v", "<f8")])


def main():
    out = Path(sys.argv[1])
    a = sys.argv[2] if len(sys.argv) > 2 else "2024-05-01"
    b = sys.argv[3] if len(sys.argv) > 3 else "2024-08-01"
    ms = lambda s: int(np.datetime64(s, "ms").astype(np.int64))
    n = 0
    with open(out, "wb") as f:
        for _, tt, vals, ifc in replay.iter_l1a("metop03", ["omni_p6"], ms(a), ms(b)):
            x = np.empty(len(tt), dtype=SAMPLE)
            x["t"], x["ifc"], x["v"] = tt, ifc.astype(np.int32), vals["omni_p6"].astype(np.float64)
            x.tofile(f)
            n += len(tt)
    print(f"samples {n} {a}..{b} -> {out}")


if __name__ == "__main__":
    main()
