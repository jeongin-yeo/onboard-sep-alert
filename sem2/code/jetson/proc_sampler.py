"""Sample per-process CPU time and resident memory of the detector nodes from Linux /proc into proc_log.csv.

proc_sampler.py -- 검출기 노드 프로세스별 CPU·메모리 표본(자원 측정용, Linux /proc 만 읽음, 추가 패키지 없음).

tegrastats 는 보드 전체(전력·RAM·코어별 CPU)를 잰다. 논문의 "MCU 급 자원" 주장은 노드 하나하나의 몫이 필요해서,
interval 초마다 /proc/<pid>/stat(utime + stime)과 /proc/<pid>/status(VmRSS, VmHWM)를 읽어 proc_log.csv 에 남긴다.
cpu_pct = 직전 표본 이후 그 프로세스의 CPU 시간 ÷ 경과 벽시계 × 100(코어 하나 = 100). 프로세스가 끝나면 그 행은 멈춘다.
Usage (from sem2/): python3 code/jetson/proc_sampler.py <result_dir> <interval_s> <이름>=<pid> [<이름>=<pid> ...]
       (SIGINT/SIGTERM 으로 끝냄)
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import csv
import os
import signal
import sys
import time

CLK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def read_cpu_ticks(pid: int):
    with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
        parts = f.read().rsplit(")", 1)[1].split()
    return int(parts[11]) + int(parts[12])           # utime + stime (필드 14·15, ')' 뒤 기준 12·13번째)


def read_mem_kb(pid: int):
    rss = hwm = None
    with open(f"/proc/{pid}/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1])
    return rss, hwm


def main(argv):
    rdir, interval = argv[1], float(argv[2])
    procs = {}
    for a in argv[3:]:
        name, pid = a.split("=")
        procs[name] = int(pid)
    stop = {"v": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(v=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(v=True))
    last = {}
    with open(os.path.join(rdir, "proc_log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["wall_ts", "name", "pid", "cpu_pct", "rss_kb", "hwm_kb"])
        while not stop["v"]:
            now = time.time()
            for name, pid in procs.items():
                try:
                    ticks = read_cpu_ticks(pid)
                    rss, hwm = read_mem_kb(pid)
                except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
                    continue
                cpu = None
                if name in last:
                    t0, k0 = last[name]
                    cpu = (ticks - k0) / CLK / max(now - t0, 1e-6) * 100.0
                last[name] = (now, ticks)
                w.writerow([f"{now:.3f}", name, pid, "" if cpu is None else f"{cpu:.2f}", rss, hwm])
            f.flush()
            time.sleep(interval)


if __name__ == "__main__":
    main(sys.argv)
