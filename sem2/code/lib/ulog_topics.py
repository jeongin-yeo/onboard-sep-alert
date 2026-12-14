"""Read the PX4 flight-log topics used by the hardware tables: from the .ulg when it is there, else from the stored extract next to it.

The flight logs are not in the repository (size; they also hold position data). For 14_56_01.ulg the two topics the paper scripts
read (cpuload, battery_status; instance 0; only the fields listed in FIELDS) are stored as <stem>_topics.npz in the same folder,
written by code/mcu/px4_sep_core_bench/ulog_extract.py. Arrays keep the dtypes of the log, so both sources give the same numbers.
"""
from pathlib import Path

import numpy as np

FIELDS = {"cpuload": ("timestamp", "load", "ram_usage"), "battery_status": ("timestamp", "connected", "voltage_v", "current_a")}


def extract_path(ulog):
    p = Path(ulog)
    return p.with_name(p.stem + "_topics.npz")


def source(ulog):
    """The file that load() would read (the .ulg first, then the extract), or None when neither is there."""
    return next((p for p in (Path(ulog), extract_path(ulog)) if p.is_file()), None)


def load(ulog, names):
    """Return (start_timestamp, {topic: {field: array}}) for instance 0 of the topics in names."""
    if Path(ulog).is_file():
        from pyulog import ULog
        u = ULog(str(ulog), message_name_filter_list=list(names))
        return u.start_timestamp, {d.name: d.data for d in u.data_list if d.multi_id == 0}
    z = np.load(extract_path(ulog), allow_pickle=False)
    return int(z["start_timestamp"]), {n: {f: z[f"{n}.{f}"] for f in FIELDS[n]} for n in names}
