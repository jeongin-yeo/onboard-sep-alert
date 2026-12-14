"""Write the two flight-log topics read by the hardware tables (cpuload, battery_status) from a PX4 .ulg into <stem>_topics.npz next to it.

Only instance 0 and the fields in code/lib/ulog_topics.FIELDS are kept, with the dtypes of the log, plus the log start time
(start_timestamp, microseconds since boot). Nothing else of the log is copied: no position topics, no board id, no parameters,
no logged text. code/7_paper/25_board_values.py, code/7_paper/26_hw_distribution.py and
outputs/paper/manuscript/build/make_supplement_figures.py read this file when the .ulg is not there. pyulog is needed.
Usage (from sem2/): python code/mcu/px4_sep_core_bench/ulog_extract.py FILE.ulg [--out FILE.npz]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(next(q for q in Path(__file__).resolve().parents if q.name == "sem2") / "code/lib"))
import ulog_topics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ulog")
    ap.add_argument("--out", default=None, help="default: <stem>_topics.npz next to the .ulg")
    a = ap.parse_args()
    if not Path(a.ulog).is_file():
        raise SystemExit(f"ulog_extract: no such file {a.ulog}")
    start, data = ulog_topics.load(a.ulog, list(ulog_topics.FIELDS))
    arrays = {"start_timestamp": np.uint64(start)}
    for name, fields in ulog_topics.FIELDS.items():
        for f in fields:
            arrays[f"{name}.{f}"] = data[name][f]
    out = Path(a.out) if a.out else ulog_topics.extract_path(a.ulog)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print("saved", out, {k: (str(v.dtype), int(np.size(v))) for k, v in arrays.items()})


if __name__ == "__main__":
    main()
