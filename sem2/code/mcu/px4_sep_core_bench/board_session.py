"""Run the Pixhawk 6X measurement session from a PC over MAVLink (USB): drive the sep_core_bench module step by step and save logs and pass/fail results.

board_session.py -- Pixhawk 6X 보드 실측 세션 실행기. 빌드·굽기·측정 순서는 같은 폴더의 README_px4.md.
굽기 전 검사: sitl/run_sitl_session.sh(SITL 에 이 실행기의 보드 단계 전부 — 보드 시험 전에 펌웨어를 디버그하는 데 썼다).

PC 가 MAVLink(USB)로 보드의 모듈을 부리고, 결과를 이 PC 와 보드 SD 카드 양쪽에 남긴다. QGroundControl 은 닫고 쓴다(COM 포트를 같이 못 씀).
단계('all' 이 도는 순서는 아래 STEPS_ALL. 배터리를 처음부터 끝까지 꽂아 둔다 — 보드 입력 전력을 battery_status(PM02D, 5 Hz 기록)로 잰다.
단계마다 logger 를 다시 시작해 로그 파일을 나누고, 대기 구간(ind 19)과 실행 구간(ind 40+모드)을 debug_value 로 표시한다):
  check  보드·펌웨어 확인(ver all, 로그 파라미터), 모듈 시작 전·후 RAM(free, top once, cpuload.ram_usage), 고속 로그 끔 + 로그 파일 새로
  a      경보 → 시동, 9 사례(Jetson J1 과 같은 사례·배속 9000·같은 규칙): Rule-gated, 표본 파일 구간을 보드가 직접 읽고 경보마다 ARM, 풀리면 DISARM
  c      자원, 9 사례 × 반복(Jetson 사례 측정과 같은 사례·배속·반복): 운용점 3개, 운용점 앞뒤 대기 구간 → CPU·전력·RAM·tick 당 시간
  e2     비행 소프트웨어와 같이 돌 때(보드 단독 'sep_core_bench auto arm', 약 35 분): 이때만 고속 로그(+16)를 켠다(logger 다시 시작, 재부팅 없음).
         판정 확인·시간, 기준선 A1 → 재생 B(경보에 시동) → 부하 C → A2. 끝나면 고속 로그를 끄고 새 로그 파일
  e3     경보 → 시동 10회(프로펠러 없이): 시연 구간(사건 #11, 192 tick)을 MAVLink 로 보내고(검출기 자리) 경보 때 시동.
         단계마다 따로: PC 송신(TIMESYNC 로 보드 시각에 맞춤) → 보드 수신 → 판정 → 명령 발행 → commander 수락 → vehicle_status 무장 → 작업이 봄
  e1     평가 기간 전체 271,680 tick 을 세 운용점(Rule 창, 상시 TCN 창, Rule-gated)으로(tick 입력 = QEMU 의 tick 입력 시험과 짝)
  e6     평가 기간 전체 2초 표본 118,005,618 개를 SD 카드 조각 파일(sep/in/s00.bin, s01.bin, s02.bin)에서 보드가 직접 읽어 세 운용점으로
         (표본 입력 = QEMU·Jetson 의 표본 입력 시험과 짝). tick 당 시간(구간화 포함)을 TCN 있는/없는 tick 으로 나눠 직접 잼, SD 읽기 시간은 따로
  e1b    2초 표본을 MAVLink 로(작은 사건 #11 5일, 사건 #58 12일, Rule-gated): 링크로 들어오는 입력의 처리량
  e5     가중치·표 올리기 = 다른 검출기: 원고 표 6 의 LRO CRaTER(달 궤도) 2024 파인튜닝
         TCN 가중치 표(SD sep/w_crater.bin, 'sep_core_bench weights load')와 같은 표 6 의 Rule-gated '2024 선택' 운용점 표를 명령으로 올리고
         (재빌드 없음) CRaTER 15분 tick 전체를 판정, 같은 코어 호스트 출력(svc_host ticks + 같은 가중치 표)과 비교, 끝나면 기본 가중치로.
  e4    신뢰성: Rule-gated 전체 기간을 하루마다 상태 저장하며 보내다가 묶음 빠짐·겹침·순서 바뀜을 일부러 넣고, 중간에 전원을 끊고
         (--manual-reboot: 사람이 USB·배터리를 뽑았다 꽂음) 저장 상태에서 이어서 끝까지 → 끊김 없이 돈 것과 같은지
준비(보드를 연결하기 전에 PC 에서): prep — 호스트 도구로 창 시작 상태·CRaTER 표·입력·기준 출력을 work/ 에 만든다.

Usage (Windows, from sem2/):
  python code/mcu/px4_sep_core_bench/board_session.py prep                      # work/sd/sep/in/s00..s02.bin(SD 카드에 복사), 사례 구간·기준 출력
  python code/mcu/px4_sep_core_bench/board_session.py prep_e5                   # e5 준비만(표 6 CRaTER 운용점·가중치 표 → work/e5_*, work/sd/sep/w_crater.bin)
  python code/mcu/px4_sep_core_bench/board_session.py all --port COM5            # 또는 단계 하나씩: check, e2, e1, ...
  python code/mcu/px4_sep_core_bench/board_session.py e1 --port COM5 --modes 3   # 한 운용점만
결과: sem2/results/px4_board_<날짜>/session_<시각>/ (session.log, steps.json) + 보드 SD 카드 sep/svNNN/, sep/runNNN/
필요: pip install pymavlink pyserial numpy pandas pyarrow
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import json
import re
import struct
import subprocess
import sys
import time
import zlib
import os
os.environ.setdefault("MAVLINK20", "1")   # DEBUG_FLOAT_ARRAY(표본·tick 묶음)는 MAVLink 2 전용. Windows pymavlink 기본은 1 이라 이 줄이 없으면 e4·e5·e1b·e1·e3 가 멈춘다(WSL SITL 은 2)
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ACTA = (_EW / "sem2")
ROOT = _EW.parent
WORK = HERE / "work"
CORE_WORK = (_EW / "sem2/code/mcu/core/work")
REF = ((_EW / "sem2/results/core_runs/source_data"))
REF_W = ACTA / "results" / "core_window_1107"
MULTI = (_EW / "other_detectors")
GCC = Path(os.environ.get("GCC", "gcc"))
MODES = {3: ("always_on_rule_window", REF_W), 4: ("always_on_classifier_window", REF_W), 2: ("gated", REF_W)}   # 세 운용점 모두 통일 결측 규칙 묶음(core_window_1107)이 기준
MODE_NAME = {3: "Rule (fraction of window)", 4: "always-on TCN (window)", 2: "rule-gated TCN"}
STATE = {"NOMINAL": 0, "PRE_ALERT": 1, "ALERT": 2}
TICK = np.dtype([("t", "<i8"), ("x", "<f8"), ("m", "<f8"), ("s", "<f8"), ("thr", "<f8"), ("p", "<f8"),
                 ("state", "i1"), ("gate", "i1"), ("ran", "i1"), ("zf", "i1")])
SAMPLE = np.dtype([("t", "<i8"), ("ifc", "<i4"), ("v", "<f8")])
BIN_MS = 900_000
E1B_WINDOWS = [("event11", "2022-07-07", "2022-07-12"), ("event58", "2025-11-08", "2025-11-20")]
E5_SET = "CRaTER"                              # 올릴 가중치·표: 원고 표 6 의 이 자료 2024 파인튜닝(시드 0)·Rule-gated '2024 선택' 운용점
E5_WEIGHTS = ACTA / "code/mcu/work/weights_crater_2024_seed0.bin"   # check_weights.py 가 E5_CKPT 에서 만든 가중치 표(export_tcn_c --blob)
E5_CKPT = MULTI / "results/transfer_hand_1202/2639264e_dev/ft_CRaTER_y2024k24_s0.pt"   # 표 6 CRaTER 파인튜닝 시드 0(check_weights.CRATER 와 같음)
E5_SD_WEIGHTS = "sep/w_crater.bin"             # SD 카드 안 경로(prep 이 work/sd/sep/w_crater.bin 에 둠 — sep/in 과 같이 복사)
SHELL = 10
OPT = {"storage": "/fs/microsd", "reboot": True, "e2_baseline": 600, "manual_reboot": False}   # 모의 비행(SITL)에서는 --storage . --no-reboot
STEPS_ALL = ["check", "e2", "a", "e3", "c", "e6", "e1b", "e5", "e4", "e1"]
STEPS_DEFAULT = STEPS_ALL                       # 모든 하드웨어에서 같은 실험(tick 입력 e1 포함). 시간이 모자라면 --steps 로 나눠 이어서
PART_REC = 50_000_000                          # 조각 파일 하나의 표본 수(펌웨어 PART_REC 와 같아야 함; 보드 NuttX 의 off_t 가 32비트)
CASES_JSON = ACTA / "results" / "jetson_cases_1018.json"    # Jetson 사례 측정과 같은 9 사례
SPEED = 9000.0                                 # Jetson 사례 측정·J1 과 같은 배속(15분 tick 이 0.1 s 마다)
IDLE_MARK = 19                                 # 대기 구간 표시(debug_value ind)
CHECK_SETTLE_S = 180                           # check 의 힙 스냅숏은 보드 가동 3분 뒤부터(부팅 직후 다른 모듈이 메모리를 잡는 동안 재지 않게)
WEIGHTS_BUILTIN = re.compile(r"weights: builtin \(compiled\) table, \d+ params, crc 00000000")   # 'weights status' 의 기본 가중치 줄(sep_core_bench.cpp weights_cmd)


def port_present(port):
    from serial.tools import list_ports
    return any(p.device.upper() == port.upper() for p in list_ports.comports())


def power_cycle(B, wait=600):
    """사람이 USB(와 배터리)를 뽑았다 꽂는다 — 전원이 끊긴 뒤 이어가기. 콘솔 reboot 를 쓰지 않는다.
    COM 포트가 실제로 사라졌다가(전원 차단) 다시 생길 때까지 기다린다(정해진 시간 뒤 바로 다시 붙으면, 사람이 뽑기 전의
    켜진 보드에 붙고 그 뒤 USB 를 뽑을 때 세션이 죽는다).
    뽑는 순서는 USB 먼저: COM 포트는 USB 를 다시 꽂을 때까지 돌아올 수 없다. 배터리를 먼저 뽑다가 보드가 순간 리셋되면
    포트가 잠깐 사라졌다 돌아와, 사람이 USB 를 뽑기 전에 다시 붙을 수 있다."""
    B.say("*** 지금 USB 를 먼저 뽑고 곧바로 배터리도 뽑으세요(전원 차단). 5 초 뒤 배터리를 먼저, 20 초 뒤 USB 를 꽂으세요. 10 분 기다립니다. ***")
    try:
        B.m.close()
    except Exception:
        pass
    end = time.time() + wait
    if str(B.port).upper().startswith("COM"):
        while port_present(B.port):
            if time.time() > end:
                raise RuntimeError(f"{B.port} 가 사라지지 않음(전원이 끊기지 않았음)")
            time.sleep(0.3)
        B.say(f"{B.port} gone (USB 뽑힘) — 배터리도 뽑고, 5 초 뒤 배터리 먼저, 20 초 뒤 USB")
        while not port_present(B.port):
            if time.time() > end:
                raise RuntimeError(f"{B.port} 가 다시 나타나지 않음")
            time.sleep(0.5)
        B.say(f"{B.port} is back, connecting")
        time.sleep(3)
    else:
        time.sleep(8)
    B.texts.clear()
    B.connect(wait=max(60, end - time.time()))


def ms(s):
    return int(np.datetime64(s, "ms").astype(np.int64))


def chunks_bits(b):
    return [float(b & 0x3FFFFF), float((b >> 22) & 0x1FFFFF), float(b >> 43)]


def chunks_f64(x):
    return chunks_bits(struct.unpack("<Q", struct.pack("<d", float(x)))[0])


def chunks_i64(v):
    return chunks_bits(int(v) & 0xFFFFFFFFFFFFFFFF)


# ---------------------------------------------------------------- 준비
def prep():
    exe = build_svc_host()
    for tag, a, _ in E1B_WINDOWS:
        r = subprocess.run([str(exe), "state", "2", str(CORE_WORK / "samples_metop03.bin"), str(ms(a)), str(WORK / f"e1b_{tag}_state.bin")],
                           capture_output=True, text=True)
        print(tag, r.stdout.strip(), r.stderr.strip())
        assert r.returncode == 0
    prep_e5(exe)
    prep_parts()
    prep_cases(exe)


def build_svc_host():
    """호스트 도구 svc_host(보드와 같은 -DSEP_MAX_BG_DAYS=1)를 빌드하고 표·상태 크기를 work/sizes.json 에(prep 과 prep_e5 단계가 같이 씀)"""
    WORK.mkdir(exist_ok=True)
    exe = WORK / "svc_host.exe"
    subprocess.run([str(GCC), "-std=c99", "-O2", "-ffp-contract=off", "-DSEP_MAX_BG_DAYS=1", "-Wall", "-I", str((_EW / "sem2/code/mcu/core")),
                    "-o", str(exe), str(HERE / "svc_host.c"), str((_EW / "sem2/code/mcu/core/sep_core.c")), str((_EW / "sem2/code/mcu/core/sep_tcn.c")), "-lm"], check=True)
    sz = subprocess.run([str(exe), "sizes"], capture_output=True, text=True).stdout.split()
    (WORK / "sizes.json").write_text(json.dumps({"cfg": int(sz[0]), "state": int(sz[1])}), encoding="utf-8")
    print("sizes (cfg, state):", sz)
    return exe


def prep_parts():
    """평가 기간 2초 표본 파일을 조각(표본 PART_REC 개 = 1 GB)으로 나눠 work/sd/sep/in/sNN.bin 에. SD 카드의 sep/in/ 에 그대로 복사한다"""
    import hashlib
    src = CORE_WORK / "samples_metop03.bin"
    d = WORK / "sd" / "sep" / "in"
    d.mkdir(parents=True, exist_ok=True)
    n = src.stat().st_size // 20
    info = {"source": src.name, "records": int(n), "part_rec": PART_REC, "parts": []}
    with open(src, "rb") as f:
        for k in range((n + PART_REC - 1) // PART_REC):
            out, h, left = d / f"s{k:02d}.bin", hashlib.sha256(), min(PART_REC, n - k * PART_REC) * 20
            with open(out, "wb") as o:
                while left:
                    b = f.read(min(left, 64 << 20))
                    o.write(b)
                    h.update(b)
                    left -= len(b)
            info["parts"].append({"file": out.name, "bytes": out.stat().st_size, "sha256": h.hexdigest()})
            print("part", out.name, out.stat().st_size)
    (WORK / "sd" / "parts.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def prep_cases(exe):
    """9 사례의 표본 구간 [i0, i1)(Jetson 공급기와 같은 [start, end)) 과 운용점마다 같은 코어 호스트 출력(새로 시작, 같은 구간)"""
    cs = json.loads(CASES_JSON.read_text(encoding="utf-8"))["cases"]
    t = np.memmap(CORE_WORK / "samples_metop03.bin", dtype=SAMPLE, mode="r")["t"]
    (WORK / "cases").mkdir(exist_ok=True)
    out = []
    for c in cs:
        i0, i1 = int(np.searchsorted(t, ms(c["start"]))), int(np.searchsorted(t, ms(c["end"])))
        e = {"case": c["case"], "start": c["start"], "measure_from": c["measure_from"], "end": c["end"], "i0": i0, "i1": i1,
             "parts": sorted({i0 // PART_REC, (i1 - 1) // PART_REC}), "expected": {}}
        for mode in (3, 4, 2):
            f = WORK / "cases" / f"{c['case']}_m{mode}.bin"
            r = subprocess.run([str(exe), "range", str(mode), str(CORE_WORK / "samples_metop03.bin"), str(i0), str(i1), str(f)],
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            o = np.fromfile(f, dtype=TICK)
            code = o["state"].astype(np.int64) + 4 * o["ran"].astype(np.int64)
            st = o["state"]
            e["expected"][str(mode)] = {"ticks": int(len(o)), "crc": expected(code), "tcn": int(o["ran"].sum()),
                                        "episodes": int(np.sum((st == 2) & np.r_[True, st[:-1] != 2]))}
        out.append(e)
        print("case", c["case"], i0, i1, e["parts"], {m: v["episodes"] for m, v in e["expected"].items()})
    (WORK / "cases.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_cases_expected()


CASES_EXPECTED = ACTA / "data" / "bundles" / "jetson_inputs" / "cases_expected_1119.json"   # Jetson J-a(arm_bench_summary)·QEMU 사례 실행의 기준


def write_cases_expected():
    """prep_cases 의 사례별 C 코어 출력(work/cases/<사례>_m<모드>.bin)에서 경보 시작·해제 tick(t_end_ms)을 뽑아 Jetson 쪽 기준 파일로.
    시작 = ALERT 로 들어간 tick, 해제 = 그 뒤 처음 ALERT 가 아닌 tick(입력 끝까지 이어지면 해제 없음)."""
    cs = json.loads((WORK / "cases.json").read_text(encoding="utf-8"))
    res = {"note": "board_session.py prep(write_cases_expected): 같은 C 코어(svc_host range, 새로 시작, 입력 끝에서 마지막 tick 닫음) 출력의 "
                   "사례별 경보 시작·해제 tick(t_end_ms). Python 코어와 같은 판정(P1). 코어 v4(통일 결측 규칙).",
           "speed": SPEED, "cases": []}
    for c in cs:
        e = {k: c[k] for k in ("case", "start", "measure_from", "end", "i0", "i1")}
        for mode in (3, 4, 2):
            o = np.fromfile(WORK / "cases" / f"{c['case']}_m{mode}.bin", dtype=TICK)
            a = o["state"] == 2
            prev = np.r_[False, a[:-1]]
            e[f"m{mode}"] = {"ticks": int(len(o)), "alert_starts": o["t"][a & ~prev].tolist(), "alert_ends": o["t"][~a & prev].tolist()}
        res["cases"].append(e)
    CASES_EXPECTED.write_text(json.dumps(res, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    print("cases expected ->", CASES_EXPECTED)


def e5_op():
    """원고 표 6 의 CRaTER Rule-gated '2024 선택' 운용점: other_detectors transfer_hand_1202/sources.json 이 가리키는 ramp_gated 폴더
    (원고 생성기 build/make_transfer_results.py 와 같은 출처)의 ramp_metrics_<자료>_gated.csv, 파인튜닝 시드 0 줄의 sel_op_gated(분 단위 창)."""
    import pandas as pd
    D = MULTI / "results/transfer_hand_1202"
    src = json.loads((D / "sources.json").read_text(encoding="utf-8"))
    f = [x["folder"] for x in src["runs"] if x["sensor"] == E5_SET and x["what"] == "ramp_gated"]
    assert len(f) == 1, f
    m = pd.read_csv(D / f[0] / f"ramp_metrics_{E5_SET}_gated.csv")
    r = m[(m.model == "Gated fine-tuned") & (m.seed == 0) & m.get("scoring", pd.Series(index=m.index, dtype=object)).isna()]
    assert len(r) == 1, (f, len(r))
    return json.loads(r.sel_op_gated.iloc[0]), f[0], float(r.f1.iloc[0])


def prep_e5(exe):
    """CRaTER 의 표 6 파인튜닝 가중치 표·Rule-gated 운용점 표(배포 Rule-gated 표에서 floor 와 운용점 칸만 바꿈 — 전이 채점
    10_transfer_hand.core_tables 와 같은 대응 opselect.apply_op)·15분 tick(빈 시각은 NaN 으로 채운 고른 격자)·같은 코어 호스트 출력(같은 가중치 표)"""
    import hashlib
    sys.path.insert(0, str((_EW / "other_detectors/code/lib")))
    import uni as U
    i = [k for k, s in enumerate(U.SETS) if s[0] == E5_SET][0]
    z = U.load(i)
    te, x = z["te"], z["x"]
    grid = np.arange(te[0], te[-1] + BIN_MS, BIN_MS, dtype=np.int64)
    xx = np.full(len(grid), np.nan)
    xx[np.searchsorted(grid, te)] = x
    assert (grid[np.searchsorted(grid, te)] == te).all()
    op, folder, f1 = e5_op()
    assert float(op["te"]) >= 0 and float(op["q"]) == 1.0 and float(op["qe"]) == 0.0, op       # Rule-gated 는 연속 조건만(전이 채점과 같음)
    kv = dict(floor=float(z["floor"]), k=float(op["kg"]), gate_n=int(op["Tg"]) // 15, alert_m=int(op["T"]) // 15, release_m=int(op["Te"]) // 15,
              tau=float(op["ts"]), tau_start=float(op["ts"]), tau_end=float(op["te"]))
    if "D" in op:                                                   # apply_op 와 같게: op 에 D 가 없으면 배포 표의 offset_min 그대로
        kv["offset_min"] = float(op["D"])
    r = subprocess.run([str(exe), "cfgx", "2", str(WORK / "e5_table.bin")] + [f"{k}={v!r}" for k, v in kv.items()], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t = np.empty(len(grid), dtype=[("t", "<i8"), ("x", "<f8")])
    t["t"], t["x"] = grid, xx
    t.tofile(WORK / "e5_ticks.bin")
    sys.path.insert(0, str(HERE.parent))
    import export_tcn_c as EX
    assert EX.write_blob(E5_CKPT, WORK / "e5_weights_check.bin") == E5_WEIGHTS.read_bytes(), "가중치 표가 E5_CKPT 에서 온 것이 아님(check_weights.py 먼저)"
    sd = WORK / "sd" / E5_SD_WEIGHTS
    sd.parent.mkdir(parents=True, exist_ok=True)
    sd.write_bytes(E5_WEIGHTS.read_bytes())
    r = subprocess.run([str(exe), "ticks", str(WORK / "e5_table.bin"), str(WORK / "e5_ticks.bin"), str(WORK / "e5_expected.bin"), str(E5_WEIGHTS)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    wcrc = re.search(r"crc ([0-9a-f]{8})", r.stdout).group(1)
    o = np.fromfile(WORK / "e5_expected.bin", dtype=TICK)
    ep = int(np.sum((o["state"] == 2) & np.r_[True, o["state"][:-1] != 2]))
    (WORK / "e5_info.json").write_text(json.dumps({
        "set": E5_SET, "mode": 2, "table": kv, "op": op, "op_source": f"other_detectors/results/transfer_hand_1202/{folder}",
        "table6_f1_seed0": f1, "weights": {"file": str(E5_WEIGHTS.relative_to(_EW)).replace("\\", "/"), "sd": E5_SD_WEIGHTS, "crc": wcrc,
                                           "sha256": hashlib.sha256(E5_WEIGHTS.read_bytes()).hexdigest(),
                                           "checkpoint": str(E5_CKPT.relative_to(_EW)).replace("\\", "/")},
        "ticks": len(grid), "rows_in_record": len(te), "episodes": ep, "tcn": int((o["ran"] == 1).sum())}, indent=1), encoding="utf-8")
    print("e5", E5_SET, "op", op, "from", folder, "ticks", len(grid), "episodes", ep, "tcn", int((o["ran"] == 1).sum()), r.stdout.strip())


# ---------------------------------------------------------------- 연결
class Board:
    def __init__(self, port, baud, log):
        self.port, self.baud, self.log, self.t0 = port, baud, log, time.time()
        self.texts, self.shell_out, self.acks, self.t_hb = [], "", [], 0.0
        self.connect()

    def say(self, s):
        line = f"[{datetime.now():%H:%M:%S} {time.time() - self.t0:8.1f}] {s}"
        print(line, flush=True)
        self.log.write(line + "\n")
        self.log.flush()

    def connect(self, wait=40):
        end = time.time() + wait
        while True:
            try:
                from pymavlink import mavutil
                self.m = mavutil.mavlink_connection(self.port, baud=self.baud, source_system=255)
                t1 = time.time() + 6
                while time.time() < t1:
                    self.beat(force=True)
                    if self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=0.5) is not None:
                        self.say(f"connected to {self.port}")
                        self.set_ack_rate()
                        return
                self.m.close()
            except Exception as e:                       # 재부팅 중에는 포트가 없다
                last = e
            if time.time() > end:
                raise RuntimeError(f"no heartbeat on {self.port} ({locals().get('last', '')}). QGroundControl 이 열려 있나요?")
            time.sleep(1.0)

    def set_ack_rate(self):
        self.m.mav.command_long_send(self.m.target_system or 1, 1, 511, 0, 250, 2000, 0, 0, 0, 0, 0)   # DEBUG_VECT 를 2 ms 간격까지

    def beat(self, force=False):
        if force or time.time() - self.t_hb >= 1.0:
            self.m.mav.heartbeat_send(6, 8, 0, 0, 0)
            self.t_hb = time.time()

    def pump(self, dur, until=None):
        """dur 초 동안(또는 until(msg) 가 참일 때까지) 받는다. until 이 잡은 메시지를 돌려줌."""
        end = time.time() + dur
        while True:
            self.beat()
            left = end - time.time()
            if left <= 0:
                return None
            msg = self.m.recv_match(blocking=True, timeout=min(left, 0.05))
            if msg is None:
                continue
            t = msg.get_type()
            if t == "STATUSTEXT":
                self.texts.append(msg.text)
                self.say(f"board: {msg.text}")
            elif t == "SERIAL_CONTROL" and msg.count:
                self.shell_out += bytes(msg.data[:msg.count]).decode("utf-8", "replace")
            if until is not None and until(msg):
                return msg

    def wait_text(self, pat, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if any(re.search(pat, s) for s in self.texts):
                return True
            self.pump(0.3)
        return any(re.search(pat, s) for s in self.texts)

    def shell(self, cmd, wait=3.0):
        self.shell_out = ""
        b = (cmd + "\n").encode()
        fl = 2 | 4                                         # RESPOND | EXCLUSIVE
        while b:
            part, b = b[:70], b[70:]
            self.m.mav.serial_control_send(SHELL, fl, 0, 0, len(part), list(part) + [0] * (70 - len(part)))
        end = time.time() + wait
        while time.time() < end:
            self.m.mav.serial_control_send(SHELL, fl, 0, 0, 0, [0] * 70)
            self.pump(0.15)
        out = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", self.shell_out)
        for line in out.splitlines():
            if line.strip():
                self.say(f"shell| {line.rstrip()}")
        return out

    def send(self, name, data):
        d = list(data) + [0.0] * (58 - len(data))
        self.m.mav.debug_float_array_send(int(time.time() * 1e6) & 0xFFFFFFFFFFFFFFFF, name.encode(), 0, d)

    def ack(self, timeout, pred=lambda a: True):
        """sv_ack 하나를 기다린다 → (x, y, z) 또는 None"""
        def is_ack(m):
            return m.get_type() == "DEBUG_VECT" and m.name.rstrip("\x00").startswith("sv_ack") and pred((m.x, m.y, m.z))
        m = self.pump(timeout, until=is_ack)
        return None if m is None else (m.x, m.y, m.z)


# ---------------------------------------------------------------- 서비스 검출기 실행
class Pass:
    """열기 → 묶음을 보내고-기다리기 → 닫기. 묶음이 빠지거나 겹쳐도 보드가 묶음 번호로 가린다."""

    def __init__(self, B, step):
        self.B, self.step, self.inj = B, step, {"drop": 0, "dup": 0, "ooo": 0}

    def ctl(self, *d, code=None, timeout=10):
        for _ in range(3):
            self.B.send("sv_ctl", [float(v) for v in d])
            a = self.B.ack(timeout, (lambda a: a[2] == code or a[2] < 0) if code is not None else (lambda a: True))
            if a is not None:
                return a
        raise RuntimeError(f"no answer to sv_ctl {d[:3]}")

    def upload(self, blob):
        self.ctl(4, code=4)
        for off in range(0, len(blob), 56):
            part = blob[off:off + 56]
            for _ in range(5):
                self.B.send("sv_up", [float(off), float(len(part))] + [float(b) for b in part])
                a = self.B.ack(2, lambda a, e=off + len(part): a[2] == 4 and int(a[0]) == e or a[2] < 0)
                if a is not None and a[2] == 4:
                    break
            else:
                raise RuntimeError(f"upload failed at {off}")
        crc = zlib.crc32(blob)
        return crc >> 16, crc & 0xFFFF

    def open(self, mode, kind, t0, save_every=0, blob=None, sleep_us=0, i0=0, i1=0, speed=0.0, arm=0):
        hi = lo = 0
        if blob is not None:
            hi, lo = self.upload(blob)
        a = self.ctl(1, mode, kind, *chunks_i64(t0), save_every, len(blob) if blob is not None else 0, hi, lo, sleep_us,
                     *chunks_i64(i0), *chunks_i64(i1), speed, arm, code=1)
        if a[2] != 1:
            raise RuntimeError(f"open failed: code {a[2]:.0f}" + (" (no sep/in/s00.bin… on the SD card? copy work/sd/sep/in)" if a[2] == -8 else ""))
        self.dirn = int(a[1])
        self.B.say(f"{self.step}: opened sv{self.dirn:03d} (mode {mode}, {['ticks', 'samples', 'file'][int(kind)]})")
        return self.dirn

    def mark(self, ind):
        """대기 구간 표시(debug_value ind, 0 = 끔): 로그에서 기준선(모듈은 떠 있고 입력 없음)을 가름"""
        self.ctl(6, ind, code=8)

    def wait_file(self, total_ticks, timeout_s):
        """파일 입력이 끝날 때까지(상태 답 z = 6). 30 s 마다 진행을 적는다"""
        t0, last = time.time(), None
        while time.time() - t0 < timeout_s:
            a = self.B.ack(30, lambda a: a[2] == 6)                    # 끝나면 보드가 스스로 답한다
            if a is not None:
                return a
            a = self.ctl(5, timeout=5)
            if a[2] == 6:
                return a
            if a[2] != 7:
                raise RuntimeError(f"file run not running: code {a[2]:.0f}")
            el = time.time() - t0
            rate = a[0] / el if el > 0 else 0
            self.B.say(f"{self.step}: {a[0]:.0f}/{total_ticks} ticks ({100 * a[0] / total_ticks:.1f} %), "
                       f"{rate:.0f} ticks/s, about {(total_ticks - a[0]) / rate / 60 if rate else float('nan'):.0f} min left, differing so far {a[1]:.0f}")
            last = a
        raise RuntimeError(f"file run did not finish in {timeout_s} s (last {last})")

    def stream(self, batches, start_seq=0, inject=False, reboot_at=None, on_reboot=None, max_rate=400):
        """batches: (name, data) 목록(묶음 번호 = 위치). 반환 마지막 답."""
        seq, n, t_last, t_rep = start_seq, len(batches), 0.0, time.time()
        a = None
        injected = set()                                             # 일부러 넣는 고장은 묶음마다 처음 한 번만(다시 보낼 때 또 넣으면 같은 곳을 맴돈다:
                                                                     # 보드의 debug_array 주제는 큐가 1 이라 연달아 온 둘 중 앞 것이 덮인다)
        while seq < n:
            if reboot_at is not None and seq >= reboot_at and on_reboot is not None:
                seq = on_reboot(seq)
                reboot_at = None
                continue
            name, data = batches[seq]
            first = inject and seq not in injected
            injected.add(seq)
            if first and seq % 509 == 17 and self.inj["drop"] < 200:       # 이 묶음을 처음 한 번은 보내지 않는다(빠짐)
                self.inj["drop"] += 1
                a = self.B.ack(0.25, lambda a, s=seq: a[0] > s or a[2] < 0)  # 답이 없을 것 → 다시 보냄
            if first and seq % 701 == 33 and seq + 1 < n:                   # 다음 묶음을 먼저(순서 바뀜)
                self.inj["ooo"] += 1
                self.B.send(*batches[seq + 1])
                self.B.ack(0.5)
            gap = 1.0 / max_rate - (time.time() - t_last)
            if gap > 0:
                time.sleep(gap)
            self.B.send(name, data)
            t_last = time.time()
            if first and seq % 853 == 51 and seq > 0:                        # 앞 묶음을 한 번 더(겹침)
                self.inj["dup"] += 1
                self.B.send(*batches[seq - 1])
            a = self.B.ack(1.5, lambda a, s=seq: a[0] > s or a[2] < 0)
            if a is None:
                self.B.say(f"{self.step}: no answer to batch {seq}, sending again")
                continue
            if a[2] < 0:
                if a[2] == -6:                                               # tick 번호 어긋남: 보드가 원하는 곳으로
                    seq = int(a[0])
                    continue
                raise RuntimeError(f"board error {a[2]:.0f} at batch {seq}")
            seq = int(a[0])
            if time.time() - t_rep > 30:
                self.B.say(f"{self.step}: batch {seq}/{n} ({100 * seq / n:.1f} %), differing ticks so far {a[1]:.0f}")
                t_rep = time.time()
        return a

    def close(self):
        self.B.shell_out = ""
        a = self.ctl(3, code=3, timeout=30)
        self.B.pump(1.0)
        logged = self.B.shell_out                                   # 닫을 때 보드 콘솔에 찍힌 요약(셸이 붙어 있으면 받음)
        out = self.B.shell(f"cat {OPT['storage']}/sep/sv{self.dirn:03d}/summary.txt", wait=4)
        return a, out if "svc crc" in out else logged + chr(10) + out


def tick_batches(x, exp_code=None, exp_p=None, per=11):
    out = []
    for seq, i0 in enumerate(range(0, len(x), per)):
        n = min(per, len(x) - i0)
        d = [float(seq), float(i0), float(n)]
        for i in range(i0, i0 + n):
            c = -1.0 if exp_code is None else float(exp_code[i])
            p = float("nan") if exp_p is None else float(exp_p[i])
            d += chunks_f64(x[i]) + [c, p]
        out.append(("sv_tk", d))
    return out


def sample_batches(s, per=8):
    out = []
    for seq, i0 in enumerate(range(0, len(s), per)):
        n = min(per, len(s) - i0)
        d = [float(seq), float(n)]
        for i in range(i0, i0 + n):
            d += chunks_i64(s["t"][i]) + chunks_f64(s["v"][i]) + [float(s["ifc"][i])]
        out.append(("sv_sm", d))
    return out


def parse_summary(txt):
    """보드 요약(셸에 찍힌 로그 또는 cat summary.txt). 줄마다 짧게 나눠 찍는다."""
    g = lambda p, f=int: (lambda m: f(m.group(1)) if m else None)(re.search(p, txt))
    return {"ticks": g(r"svc sv\d+ \w+ mode \d+ ticks (\d+)"), "samples": g(r"svc sv\d+ \w+ mode \d+ ticks \d+ samples (\d+)"),
            "tcn": g(r"svc tcn (\d+) gate"), "gate": g(r"gate (\d+) alert_ticks"), "alert_ticks": g(r"alert_ticks (\d+)"), "episodes": g(r"episodes (\d+)"),
            "compared": g(r"svc compared (\d+)"), "state_differs": g(r"state_diff (\d+)"), "tcn_run_differs": g(r"ran_diff (\d+)"),
            "score_differs": g(r"p_diff (\d+)"), "max_dp": g(r"maxdp ([0-9.e+-]+)", float), "crc": g(r"svc crc ([0-9a-f]+)", str),
            "t_first": g(r"first (-?\d+) last"), "t_last": g(r"last (-?\d+)"),
            "no_tcn_mean_us": g(r"svc no_tcn n \d+ mean ([0-9.]+)", float), "no_tcn_max_us": g(r"svc no_tcn n \d+ mean [0-9.]+ max ([0-9.]+)", float),
            "tcn_mean_us": g(r"svc tcn_tick n \d+ mean ([0-9.]+)", float), "tcn_max_us": g(r"svc tcn_tick n \d+ mean [0-9.]+ max ([0-9.]+)", float),
            "e2e_mean_us": g(r"svc e2e n \d+ mean ([0-9.]+)", float), "e2e_max_us": g(r"svc e2e n \d+ mean [0-9.]+ max ([0-9.]+)", float),
            "sample_mean_us": g(r"svc sample mean ([0-9.]+)", float), "dup": g(r"svc dup (\d+)"), "ooo": g(r"ooo (\d+)"),
            "saves": g(r"saves (\d+)"), "restores": g(r"restores (\d+)"),
            "no_tcn_n": g(r"svc no_tcn n (\d+)"), "tcn_n": g(r"svc tcn_tick n (\d+)"), "e2e_n": g(r"svc e2e n (\d+)"),
            "e2e_tcn_n": g(r"svc e2e_tcn n (\d+)"), "e2e_tcn_mean_us": g(r"svc e2e_tcn n \d+ mean ([0-9.]+)", float),
            "e2e_tcn_max_us": g(r"svc e2e_tcn n \d+ mean [0-9.]+ max ([0-9.]+)", float),
            "read_n": g(r"svc read n (\d+)"), "read_mean_us": g(r"svc read n \d+ mean ([0-9.]+)", float),
            "read_max_us": g(r"svc read n \d+ mean [0-9.]+ max ([0-9.]+)", float), "wall_s": g(r"wall ([0-9.]+) s", float),
            "arm": parse_arm(txt)}


ARM_CODE = {1: "armed", 2: "disarmed", 3: "disarm skipped (already disarmed)", 4: "arm skipped (already armed)", -1: "command not taken",
            -2: "no vehicle_status"}


def parse_arm(txt):
    """보드 요약의 시동 줄: 'svc arm i code c tick t dec T' + 'svc arm i cmd a ack b vs c seen d' (판정 시각에서 us)"""
    ev = {}
    for m in re.finditer(r"svc arm (\d+) code (-?\d+) tick (-?\d+) dec (\d+)", txt):
        ev.setdefault(int(m.group(1)), {}).update(code=int(m.group(2)), tick=int(m.group(3)), t_dec=int(m.group(4)))
    for m in re.finditer(r"svc arm (\d+) cmd (-?\d+) ack (-?\d+) vs (-?\d+) seen (\d+)", txt):
        ev.setdefault(int(m.group(1)), {}).update(cmd_us=int(m.group(2)), ack_us=int(m.group(3)), vs_us=int(m.group(4)), seen_us=int(m.group(5)))
    return [dict(i=k, event=ARM_CODE.get(v.get("code"), str(v.get("code"))), **v) for k, v in sorted(ev.items())]


def expected(code_seq):
    """기준 출력(상태 + 4 × TCN 실행)의 CRC32 — 보드 summary 의 state CRC32 와 같아야 한다"""
    return f"{zlib.crc32(np.asarray(code_seq, np.uint8).tobytes()):08x}"


def ref_mode(mode):
    import pandas as pd
    name, d = MODES[mode]
    r = pd.read_parquet(d / f"core_ticks_{name}.parquet")
    code = r.state.map(STATE).to_numpy(np.int64) + 4 * np.isfinite(r.score.to_numpy()).astype(np.int64)
    return r, code


# ---------------------------------------------------------------- 단계
def ram_snap(B):
    """작업별 CPU·스택(top 의 USED 는 작업이 시작된 뒤의 최고 수위)과 힙(free) 한 번. SITL 에는 top 이 없다(응답만 남음)"""
    return {"time": datetime.now().isoformat(timespec="seconds"), "free": B.shell("free", wait=2), "top": B.shell("top once", wait=4)}


def board_uptime(B):
    """보드 가동 시간 s(top 의 'Uptime: … s total' 줄). 없으면(SITL) None"""
    m = re.search(r"Uptime:\s*([\d.]+)s total", B.shell("top once", wait=4))
    return float(m.group(1)) if m else None


def settle_boot(B, res, key):
    """부팅 직후(다른 모듈이 아직 메모리를 잡는 중일 수 있음)에는 힙을 재지 않게 가동 CHECK_SETTLE_S 까지 기다림"""
    up = board_uptime(B)
    if up is not None and up < CHECK_SETTLE_S:
        B.say(f"check: board uptime {up:.0f} s — waiting {CHECK_SETTLE_S - up:.0f} s before the heap snapshot")
        B.pump(CHECK_SETTLE_S - up)
        up = board_uptime(B)
    res[key] = up


def step_check(B, res):
    out = B.shell("ver all", wait=3)
    res["ver"] = out
    B.shell("param show SDLOG_*", wait=3)
    B.shell("sep_core_bench svc stop", wait=3)                  # 모듈 작업이 없는 상태의 RAM(실행 중 RAM R3 의 기준)
    res["log_profile_before_svc"] = set_log(B, False)
    settle_boot(B, res, "uptime_before_svc_s")
    time.sleep(15)
    res["ram_before_svc"] = ram_snap(B)
    out = B.shell("sep_core_bench svc start", wait=4)
    if "reboot the board" in out:
        if OPT["manual_reboot"] or not OPT["reboot"]:
            B.say("로그 파라미터를 바꿨습니다. 보드를 껐다 켜고 같은 명령을 다시 실행하세요.")
            sys.exit(2)
        # 사람이 USB 를 뽑는 대신 콘솔 reboot(e4 의 자동 재부팅과 같은 길)로 껐다 켜고, 다시 붙어 이어간다
        B.say("로그 파라미터를 바꿨습니다 — 콘솔 reboot 로 껐다 켜고 이어갑니다")
        res["check_reboot_s"] = reboot_board(B, "logging parameters changed")
        stop_svc(B)
        # 시작 전 스냅숏을 재부팅 뒤에 다시(앞뒤 스냅숏이 같은 부팅에서, 가동 3분 뒤)
        settle_boot(B, res, "uptime_before_svc_s")
        time.sleep(15)
        res["ram_before_svc"] = ram_snap(B)
        out = B.shell("sep_core_bench svc start", wait=4)
    if "svc started" not in out and "already running" not in out:
        raise RuntimeError("svc did not start")
    res["log_profile_check"] = set_log(B, False)
    m = re.search(r"detector state (\d+) B, table (\d+) B", out)
    sz = json.loads((WORK / "sizes.json").read_text(encoding="utf-8")) if (WORK / "sizes.json").exists() else None
    if m and sz:
        res["sizes_board"], res["sizes_host"] = [int(m.group(2)), int(m.group(1))], [sz["cfg"], sz["state"]]
        if res["sizes_board"] != res["sizes_host"]:
            raise RuntimeError(f"struct sizes differ board {res['sizes_board']} host {res['sizes_host']}")
    time.sleep(15)
    res["ram_after_svc"] = ram_snap(B)


def ensure_svc(B):
    out = B.shell("sep_core_bench svc start", wait=3)
    if "svc started" not in out and "already running" not in out:
        raise RuntimeError("svc did not start: " + out[-200:])
    B.ack(3, lambda a: a[2] == 5)


def step_e1(B, res, modes):
    T = np.fromfile(CORE_WORK / "ticks_in.bin", dtype=[("t", "<i8"), ("x", "<f8")])
    for mode in modes:
        r, code = ref_mode(mode)
        assert (r.t_end_ms.to_numpy() == T["t"]).all()
        p = np.where(np.isfinite(r.score), r.score.to_numpy(np.float64).astype(np.float32), np.nan)
        P = Pass(B, f"e1 mode {mode}")
        t0 = time.time()
        P.open(mode, 0, int(T["t"][0]))
        last = P.stream(tick_batches(T["x"], code, p))
        a, txt = P.close()
        s = parse_summary(txt)
        ep = int(np.sum((r.state.to_numpy() == "ALERT") & np.r_[True, r.state.to_numpy()[:-1] != "ALERT"]))
        exp = {"ticks": len(T), "tcn": int(np.isfinite(r.score).sum()), "episodes": ep, "crc": expected(code)}
        ok = s["state_differs"] == 0 and s["tcn_run_differs"] == 0 and s["score_differs"] == 0 and all(s[k] == v for k, v in exp.items())
        res[f"e1_mode{mode}"] = {"sv": P.dirn, "board": s, "expected": exp, "pass": ok, "minutes": round((time.time() - t0) / 60, 1)}
        B.say(f"e1 mode {mode} ({MODE_NAME[mode]}): {'PASS' if ok else 'FAIL'} — board {s} expected {exp}")


def step_e6(B, res, modes, sleep_us=1000, limit=0):
    """평가 기간 전체 2초 표본을 SD 카드 파일에서(보드가 직접 읽음). 기준 = 파이썬 코어 출력(tick 입력과 같은 tick, check_core 의 표본 대조와 같음)"""
    for mode in modes:
        r, code = ref_mode(mode)
        t_ref = r.t_end_ms.to_numpy()
        P = Pass(B, f"e6 file mode {mode}")
        t0 = time.time()
        P.open(mode, 2, 0, sleep_us=sleep_us, i0=0, i1=limit)       # limit 0 = 조각 파일 전부(평가 기간 전체), SITL 은 앞부분만
        P.wait_file(len(t_ref), 6 * 3600)
        _, txt = P.close()
        s = parse_summary(txt)
        ok = s["t_first"] is not None and bool(s["ticks"])
        exp = None
        if ok:
            k0, k1 = np.searchsorted(t_ref, s["t_first"]), np.searchsorted(t_ref, s["t_last"])
            c = code[k0:k1 + 1] & 3
            exp = {"ticks": int(k1 - k0 + 1), "crc": expected(code[k0:k1 + 1]), "tcn": int(np.isfinite(r.score.to_numpy()[k0:k1 + 1]).sum()),
                   "episodes": int(np.sum((c == 2) & np.r_[True, c[:-1] != 2]))}
            ok = s["ticks"] == exp["ticks"] and s["crc"] == exp["crc"] and s["tcn"] == exp["tcn"]
        res[f"e6_mode{mode}"] = {"sv": P.dirn, "board": s, "expected": exp, "pass": bool(ok), "sleep_us": sleep_us,
                                 "minutes": round((time.time() - t0) / 60, 1)}
        B.say(f"e6 file mode {mode} ({MODE_NAME[mode]}): {'PASS' if ok else 'FAIL'} — board {s} expected {exp}")


def load_cases(names=None):
    cs = json.loads((WORK / "cases.json").read_text(encoding="utf-8"))
    return [c for c in cs if not names or c["case"] in names]


def case_pass(B, res_key, c, mode, rep_i, arm, top=False):
    """사례 하나: 새로 시작(배포 표) → 표본 구간 [i0, i1) 을 배속 9000 으로 보드가 직접 읽음 → 닫고 요약. 기준 = 같은 코어 호스트 출력"""
    P = Pass(B, f"{res_key} {c['case']} mode {mode} rep {rep_i}")
    t0 = time.time()
    P.open(mode, 2, 0, i0=c["i0"], i1=c["i1"], speed=SPEED, arm=1 if arm else 0)
    exp = c["expected"][str(mode)]
    snap = None
    if top:                                                     # 운용점마다 한 번: 작업별 CPU·스택, 힙(재생 중)
        time.sleep(30)
        snap = {"top": B.shell("top once", wait=4), "free": B.shell("free", wait=2)}
    P.wait_file(exp["ticks"], 3600)
    _, txt = P.close()
    s = parse_summary(txt)
    ok = s["ticks"] == exp["ticks"] and s["crc"] == exp["crc"] and s["tcn"] == exp["tcn"]
    if arm:
        n_arm = sum(1 for e in s["arm"] if e.get("code") == 1)
        ok = ok and n_arm == exp["episodes"] and all(e.get("code") in (1, 2, 3) for e in s["arm"])
    r = {"case": c["case"], "mode": mode, "rep": rep_i, "sv": P.dirn, "board": s, "expected": exp, "pass": bool(ok),
         "minutes": round((time.time() - t0) / 60, 2), "snapshot": snap}
    B.say(f"{res_key} {c['case']} mode {mode} rep {rep_i}: {'PASS' if ok else 'FAIL'} — ticks {s['ticks']}/{exp['ticks']} crc {s['crc']}/{exp['crc']}"
          + (f" arm {[(e['event'], e.get('seen_us')) for e in s['arm']]}" if arm else "") + f", {r['minutes']} min")
    return r


def idle(B, res, key, seconds):
    """대기 구간: 모듈은 떠 있고 입력 없음(Jetson 의 '노드는 떠 있고 자료 없음'과 같은 기준선). 0.5 s 마다 ind 19 표시"""
    P = Pass(B, key)
    P.mark(IDLE_MARK)
    B.say(f"{key}: idle {seconds} s")
    t_end = time.time() + seconds
    while time.time() < t_end:
        B.pump(min(5.0, t_end - time.time()))
    P.mark(0)
    res.setdefault("idle", []).append({"key": key, "seconds": seconds, "end": datetime.now().isoformat(timespec="seconds")})


def step_a(B, res, reps, cases):
    """경보 → 시동, 9 사례(Rule-gated, Jetson J1 과 같은 사례·배속·규칙). 프로펠러 없음, 배터리 꽂힘, 조종기 켜짐(Stabilized)"""
    set_log(B, False)
    out = []
    for k in range(1, reps + 1):
        for c in load_cases(cases):
            out.append(case_pass(B, "a", c, 2, k, arm=True))
            res["a"] = {"runs": out, "pass": all(r["pass"] for r in out)}


def step_c(B, res, modes, reps, cases, idle_s):
    """자원, 9 사례 × reps(Jetson 사례 측정과 같은 사례·배속·반복). 운용점마다: 대기 → 사례들 → (마지막에) 대기. 시동 없음"""
    set_log(B, False)
    out = []
    idle(B, res, "c idle before", idle_s)
    for mode in modes:
        for k in range(1, reps + 1):
            for j, c in enumerate(load_cases(cases)):
                out.append(case_pass(B, "c", c, mode, k, arm=False, top=(k == 1 and j == 0)))
                res["c"] = {"runs": out, "pass": all(r["pass"] for r in out)}
        # 운용점의 사례를 다 돈 뒤(대기 구간 전) 한 번 더 — 스택 최고 수위가 첫 사례 30초 시점만이 아니게(작업은 운용점 사이에 그대로라 누적 최고)
        res.setdefault("c_snapshot_end", {})[str(mode)] = ram_snap(B)
        idle(B, res, f"c idle after mode {mode}", idle_s)


def step_e1b(B, res):
    import pandas as pd
    S = np.memmap(CORE_WORK / "samples_metop03.bin", dtype=SAMPLE, mode="r")
    r, code = ref_mode(2)
    t_ref = r.t_end_ms.to_numpy()
    for tag, a, b in E1B_WINDOWS:
        i0, i1 = np.searchsorted(S["t"], ms(a)), np.searchsorted(S["t"], ms(b))
        win = np.array(S[i0:i1])
        blob = (WORK / f"e1b_{tag}_state.bin").read_bytes()
        P = Pass(B, f"e1b {tag}")
        t0 = time.time()
        P.open(8, 1, 0, blob=blob)
        P.stream(sample_batches(win))
        _, txt = P.close()
        s = parse_summary(txt)
        ok = s["t_first"] is not None and s["ticks"]
        if ok:
            k0, k1 = np.searchsorted(t_ref, s["t_first"]), np.searchsorted(t_ref, s["t_last"])
            exp = {"ticks": int(k1 - k0 + 1), "crc": expected(code[k0:k1 + 1]), "tcn": int(np.isfinite(r.score.to_numpy()[k0:k1 + 1]).sum())}
            ok = s["ticks"] == exp["ticks"] and s["crc"] == exp["crc"] and s["tcn"] == exp["tcn"]
        else:
            exp = None
        res[f"e1b_{tag}"] = {"sv": P.dirn, "samples_sent": len(win), "board": s, "expected": exp, "pass": bool(ok),
                             "minutes": round((time.time() - t0) / 60, 1)}
        B.say(f"e1b {tag}: {'PASS' if ok else 'FAIL'} — {len(win)} samples, board {s}, expected {exp}")


def step_e5(B, res):
    T = np.fromfile(WORK / "e5_ticks.bin", dtype=[("t", "<i8"), ("x", "<f8")])
    o = np.fromfile(WORK / "e5_expected.bin", dtype=TICK)
    assert (o["t"] == T["t"]).all()
    code = o["state"].astype(np.int64) + 4 * (o["ran"] == 1)
    info = json.loads((WORK / "e5_info.json").read_text(encoding="utf-8"))
    # 표 6 의 운용점 선택 규칙(공통 격자 D·개발 F1 1순위)으로 나온 지금 운용점과 prep_e5 가 만든 것이 같을 때만 보드에서 잰다
    op_now, src_now, _ = e5_op()
    man = json.loads((MULTI / "results/transfer_hand_1202" / src_now / f"ramp_manifest_{E5_SET}_gated.json").read_text(encoding="utf-8"))
    if info.get("op") != op_now or Path(info.get("op_source", "")).name != src_now or not man.get("gated_D") or man.get("pick") != "best":
        res["e5"] = {"set": E5_SET, "op": info.get("op"), "op_source": info.get("op_source"), "op_now": op_now, "op_source_now": src_now,
                     "gated_D": man.get("gated_D"), "pick": man.get("pick"), "pass": False}
        B.say(f"e5 STOPPED: work/e5_info.json 의 운용점(출처 {info.get('op_source')})이 표 6 의 지금 출처({src_now}, gated_D {man.get('gated_D')}, "
              f"pick {man.get('pick')})와 다르거나 선택 규칙(공통 격자 D·개발 F1 1순위) 결과가 아님 — PC 에서 'python board_session.py prep_e5' 뒤 다시")
        return
    t0 = time.time()
    # 가중치 표 먼저(보드 명령은 판정 서비스가 멈췄을 때만 받음 — sep_core_bench.cpp weights_cmd). 서비스를 다시 켜도 올린 표는 남는다
    B.shell("sep_core_bench svc stop", wait=3)
    wl = B.shell(f"sep_core_bench weights load {OPT['storage']}/{E5_SD_WEIGHTS}", wait=4)
    w_ok = "accepted" in wl and info["weights"]["crc"] in wl
    B.shell("sep_core_bench svc start", wait=4)
    if not w_ok:
        res["e5"] = {"set": E5_SET, "weights_load": wl, "pass": False}
        B.say(f"e5 weights load FAILED (SD 에 {E5_SD_WEIGHTS} 가 있는지 — work/sd/sep 을 복사): {wl.strip()[-200:]}")
        res["e5"]["weights_restore"] = restore_weights(B).strip()   # 올라가긴 했는데 CRC 가 다를 때도 기본으로(뒤 단계)
        return
    P = Pass(B, f"e5 weights + table upload ({E5_SET})")
    try:
        P.open(9, 0, int(T["t"][0]), blob=(WORK / "e5_table.bin").read_bytes())
        # Rule-gated e5 는 TCN 이 도니 점수도 대조(e4 와 같게 float32, TCN tick 에만 — 올린 가중치 표의 점수가 호스트 기준과 1e-5 안인지)
        p = np.where(o["ran"] == 1, o["p"], np.nan).astype(np.float32)
        P.stream(tick_batches(T["x"], code, p))
        _, txt = P.close()
    except Exception:                                           # 중간에 끊겨도 기본 가중치로 되돌려 보고 멈춤
        try:
            restore_weights(B)
        except Exception as e2:
            B.say(f"e5: weights restore after the error failed too ({e2}) — USB 를 뽑았다 꽂고 다시")
        raise
    s = parse_summary(txt)
    st = code & 3                                              # 상태만(code = 상태 + 4×TCN 실행 — Rule-gated e5 는 TCN 이 돈 tick 에서 경보가 시작함, e6 와 같게)
    ep = int(np.sum((st == 2) & np.r_[True, st[:-1] != 2]))
    exp = {"ticks": len(T), "episodes": ep, "crc": expected(code), "tcn": int((o["ran"] == 1).sum())}
    ok = s["state_differs"] == 0 and s["tcn_run_differs"] == 0 and s["score_differs"] == 0 and all(s[k] == v for k, v in exp.items())
    res["e5"] = {"sv": P.dirn, "set": E5_SET, "mode": info.get("mode"), "table": info["table"], "op": info.get("op"),
                 "weights": info.get("weights"), "weights_load": wl.strip(), "weights_restore": None, "board": s, "expected": exp,
                 "pass": ok, "minutes": round((time.time() - t0) / 60, 1)}
    B.say(f"e5 weights + table upload: {'PASS' if ok else 'FAIL'} — board {s} expected {exp}")
    # 결과를 적은 뒤 기본(컴파일된) 가중치로 되돌리고 확인 — 뒤 단계는 배포 가중치. 확인이 안 되면 여기서 세션이 멈춘다(e5 결과는 남음)
    res["e5"]["weights_restore"] = restore_weights(B).strip()
    B.say("e5: weights back to builtin (confirmed)")


def step_e4(B, res):
    T = np.fromfile(CORE_WORK / "ticks_in.bin", dtype=[("t", "<i8"), ("x", "<f8")])
    r, code = ref_mode(2)
    p = np.where(np.isfinite(r.score), r.score.to_numpy(np.float64).astype(np.float32), np.nan)
    batches = tick_batches(T["x"], code, p)
    P = Pass(B, "e4 gated + faults + reboot")
    t0 = time.time()
    P.open(2, 0, int(T["t"][0]), save_every=96)
    info = {}

    def reboot(seq):
        tr = time.time()
        if OPT["manual_reboot"]:
            B.say(f"e4: power cut at batch {seq} (state saved every 96 ticks)")
            power_cycle(B)
            info["reconnect_s"] = round(time.time() - tr, 1)
            info["power_cut"] = True
        elif OPT["reboot"]:
            B.say(f"e4: rebooting the board at batch {seq} (state saved every 96 ticks)")
            try:
                B.shell("reboot", wait=1.5)
            except Exception:
                pass
            try:
                B.m.close()
            except Exception:
                pass
            time.sleep(3)
            B.texts.clear()
            B.connect(wait=120)
            info["reconnect_s"] = round(time.time() - tr, 1)
        else:                                                      # 모의 비행: 작업만 멈췄다 다시(재부팅하면 SITL 이 끝남)
            B.say(f"e4: restarting the service task at batch {seq} (no reboot in simulation)")
            B.shell("sep_core_bench svc stop", wait=3)
        ensure_svc(B)
        a = P.ctl(2, P.dirn, code=2, timeout=15)
        if a[2] != 2:
            raise RuntimeError(f"resume failed: code {a[2]:.0f}")
        info.update(rebooted_at_batch=seq, resumed_at_batch=int(a[0]), resume_s=round(time.time() - tr, 1))
        B.say(f"e4: resumed at batch {int(a[0])} ({info['resume_s']} s after the reboot command)")
        return int(a[0])

    P.stream(batches, inject=True, reboot_at=len(batches) // 2, on_reboot=reboot)
    _, txt = P.close()
    s = parse_summary(txt)
    exp = {"ticks_at_least": len(T), "tcn_at_least": int(np.isfinite(r.score).sum()), "crc": expected(code)}
    ok = s["state_differs"] == 0 and s["tcn_run_differs"] == 0 and s["score_differs"] == 0 and s["crc"] == exp["crc"] and s["restores"] == 1
    res["e4"] = {"sv": P.dirn, "board": s, "expected": exp, "injected": P.inj, **info, "pass": ok, "minutes": round((time.time() - t0) / 60, 1)}
    B.say(f"e4: {'PASS' if ok else 'FAIL'} — injected {P.inj}, board {s}")


def demo_ticks():
    s = (HERE / "px4_vectors_demo.h").read_text(encoding="utf-8")
    body = re.search(r"static const double SD_X\[\d+\] = \{(.*?)\};", s, re.S).group(1)
    return [float("nan") if v.strip() == "NAN" else float(v) for v in body.replace("\n", " ").split(",") if v.strip()]


def timesync(B, n=20):
    """MAVLink TIMESYNC 로 보드 시각(hrt, ns) − PC 시각(ns). 왕복이 짧은 절반의 중앙값. 반환 (offset_ns, rtt_ns 중앙값)"""
    got = []
    for _ in range(n):
        ts1 = time.time_ns()
        B.m.mav.timesync_send(0, ts1)
        m = B.pump(0.5, until=lambda m, t=ts1: m.get_type() == "TIMESYNC" and m.tc1 != 0 and m.ts1 == t)
        t2 = time.time_ns()
        if m is not None:
            got.append((t2 - ts1, m.tc1 - (ts1 + (t2 - ts1) // 2)))
        B.pump(0.05)
    if not got:
        return None, None
    got.sort()
    half = got[:max(1, len(got) // 2)]
    return int(np.median([o for _, o in half])), int(np.median([r for r, _ in half]))


def step_e3(B, res, n=10, rate=4.0):
    stop_svc(B)
    x = demo_ticks()
    runs = []
    for k in range(n):
        B.texts.clear()
        off_ns, rtt_ns = timesync(B)
        out = B.shell("sep_core_bench feed arm -t 5", wait=3)
        m = re.search(r"results in (\S+)/feed\.txt", out)
        if not B.wait_text(r"SEP feed: ready", 30):
            raise RuntimeError("feed did not reach phase B")
        t_next = time.time()
        sent = []
        for i, v in enumerate(x):
            b = struct.unpack("<Q", struct.pack("<d", v))[0]
            sent.append(time.time_ns())
            B.m.mav.debug_float_array_send(int(time.time() * 1e6), b"sep_in", i, chunks_bits(b) + [0.0] * 55)
            t_next += 1.0 / rate
            B.pump(max(0.0, t_next - time.time()))
        B.wait_text(r"SEP bench finished", 60)
        txt = B.shell("sep_core_bench flight status", wait=3)            # 사건·입력 줄(보드·SITL 둘 다)
        if m:
            txt += B.shell(f"cat {m.group(1)}/feed.txt", wait=3)          # SD 카드의 같은 내용(보드에서만 cat 이 있음)
        ev = re.findall(r"event \d+: phase B pass \d+ tick (\d+) code (-?\d+) \(([^)]*)\), state change ([\d.]+) ms", txt)
        tm = re.findall(r"event \d+ us rx (\d+) dec (\d+) cmd (-?\d+) ack (-?\d+) status (-?\d+) seen (\d+)", txt)
        ev, tm = list(dict.fromkeys(ev)), list(dict.fromkeys(tm))   # 보드에서는 flight status 와 feed.txt 에 같은 사건이 두 번 찍히므로 겹친 것을 없앤다
        inp = re.search(r"input ticks (\d+) same (\d+) ignored \d+ lost (\d+).*?input rx->decision mean (\d+) us max (\d+) us", txt, re.S)
        stages = []
        for e, t in zip(ev, tm):                                    # 단계별 [us]. 판정 기준 상대값, 링크 = PC 송신 → 보드 수신
            idx, (rx, dec, cmd, ack_, st, seen) = int(e[0]), (int(v) for v in t)
            link = (rx - (sent[idx] + off_ns) / 1000.0) if (off_ns is not None and rx and idx < len(sent)) else None
            stages.append({"tick": idx, "code": int(e[1]), "link_us": link, "rx_to_decision_us": dec - rx if rx else None,
                           "decision_to_command_us": cmd, "command_to_ack_us": ack_ - cmd if ack_ >= 0 and cmd >= 0 else None,
                           "decision_to_ack_us": ack_, "decision_to_status_us": st, "decision_to_seen_us": seen})
        runs.append({"run": k, "dir": m.group(1) if m else None, "events": ev, "stages": stages, "timesync_offset_ns": off_ns,
                     "timesync_rtt_ns": rtt_ns, "input": inp.groups() if inp else None,
                     "differ": re.findall(r"\bB\s+[\d.]+ s\s+ticks (\d+)\s+differ (\d+)", txt)})
        B.say(f"e3 cycle {k + 1}/{n}: stages {stages}, input {inp.groups() if inp else None}, timesync rtt {rtt_ns} ns")
        B.pump(3)
    arm = [float(e[3]) for r_ in runs for e in r_["events"] if e[1] == "6"]
    res["e3"] = {"runs": runs, "arm_ms": arm, "pass": len(arm) == n}
    B.say(f"e3: armed {len(arm)} of {n}, decision -> armed ms {arm}")
    ensure_svc(B)


def set_log(B, high):
    """SDLOG_PROFILE 의 고속(+16)을 켜거나 끄고(+32 디버그는 늘), logger 를 다시 시작해 새 로그 파일을 연다(rc.logging 과 같은 인자).
    e2 동안만 고속으로: 제어 루프 주기를 재는 데 필요하고, 나머지 단계에서 SD 카드를 채우지 않는다"""
    out = B.shell("param show SDLOG_PROFILE", wait=2)
    m = re.search(r"SDLOG_PROFILE\s*\[[^\]]*\]\s*:\s*(\d+)", out) or re.search(r"SDLOG_PROFILE\D+(\d+)", out)
    if not m:
        raise RuntimeError("cannot read SDLOG_PROFILE")
    v = int(m.group(1))
    new = (v | 32 | 16) if high else ((v | 32) & ~16)
    if new != v:
        B.shell(f"param set SDLOG_PROFILE {new}", wait=2)
    B.shell("logger stop", wait=3)
    B.shell(f"logger start -b 8 -t {'-f' if OPT['storage'] != '.' else ''}".strip(), wait=3)
    B.say(f"log: SDLOG_PROFILE {v} -> {new}, logger restarted ({'high rate' if high else 'default rate'})")
    return new


def stop_svc(B):
    out = B.shell("sep_core_bench svc stop", wait=3)
    if "did not stop" in out:
        raise RuntimeError("svc did not stop")


def restore_weights(B, tries=3):
    """e5 뒤 기본(컴파일된) 가중치로 되돌리고 'weights status' 로 확인(보드는 판정 서비스가 멈췄을 때만 가중치 명령을 받음 —
    안 멈췄으면 다시). 끝내 확인이 안 되면 멈춘다: 뒤 단계(e6·e1b·e1)가 올린 CRaTER 가중치로 몇 시간 돈 뒤 FAIL 하지 않게. 반환: 보드 응답"""
    out = ""
    for k in range(tries):
        try:
            stop_svc(B)
            out = B.shell("sep_core_bench weights builtin", wait=3) + B.shell("sep_core_bench weights status", wait=3)
        except RuntimeError as e:
            out = str(e)
        if WEIGHTS_BUILTIN.search(out):
            ensure_svc(B)
            return out
        B.say(f"weights restore {k + 1}/{tries} not confirmed — again")
        B.pump(5)
    raise RuntimeError("e5: weights not back to builtin — USB 를 뽑았다 꽂고(재부팅 = 기본 가중치) e5 를 뺀 단계로 다시: " + out.strip()[-200:])


def reboot_board(B, why):
    """보드를 재부팅하고 다시 연결해 서비스를 띄운다. 반환: 재부팅 명령부터 서비스 준비까지 s"""
    tr = time.time()
    if OPT["manual_reboot"]:
        B.say(f"power cycle ({why})")
        power_cycle(B)
        ensure_svc(B)
        return round(time.time() - tr, 1)
    B.say(f"rebooting the board ({why})")
    try:
        B.shell("reboot", wait=1.5)
    except Exception:
        pass
    try:
        B.m.close()
    except Exception:
        pass
    time.sleep(3)
    B.texts.clear()
    B.connect(wait=120)
    ensure_svc(B)
    return round(time.time() - tr, 1)


def step_e2(B, res):
    stop_svc(B)
    res["log_profile_e2"] = set_log(B, True)
    B.texts.clear()
    out = B.shell(f"sep_core_bench auto arm -t {OPT['e2_baseline']}", wait=5)
    m = re.search(r"results in (\S+?) ", out)
    if "reboot the board" in out:
        raise RuntimeError("logging parameters changed: reboot and run again")
    B.say("e2: running about 35 min (A1 10 min, B 3.2 min with the arm test, C 10 min, A2 10 min). Do not touch the board.")
    ok = B.wait_text(r"SEP bench finished", 3 * OPT["e2_baseline"] + 15 * 60)
    d = m.group(1) if m else None
    bench = B.shell(f"cat {d}/bench.txt", wait=4) if d else ""
    plan = B.shell(f"cat {d}/plan.txt", wait=4) if d else ""
    st = B.shell("sep_core_bench flight status", wait=3)          # 단계 줄(A1·B·C·A2: ticks·differ·late), SITL 에는 cat 이 없어 이것으로도 판정
    txt = bench + plan + st
    diff = re.findall(r"differ (\d+)", txt)
    late = re.findall(r"late (\d+)", txt)
    res["e2"] = {"dir": d, "finished": ok, "bench": bench, "plan": plan, "status": st,
                 "pass": bool(ok) and bool(diff) and all(v == "0" for v in diff) and all(v == "0" for v in late)}
    set_log(B, False)                                          # 고속 기록 끝, 새 로그 파일(재부팅 없음)
    ensure_svc(B)


def keep_awake():
    """무인 실행(몇 시간) 동안 Windows 가 절전에 들어가지 않게 — 이 프로세스가 도는 동안만(끝나면 풀림).
    Windows 업데이트의 자동 재시작은 막지 못한다(측정 전에 업데이트를 일시 중지해 둔다). 반환: 걸었는지"""
    if os.name != "nt":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001))   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prep", "prep_e5", "check", "a", "c", "e1", "e1b", "e2", "e3", "e4", "e5", "e6", "all"])
    ap.add_argument("--port", default=None)
    ap.add_argument("--baud", type=int, default=57600)
    ap.add_argument("--modes", default="3,4,2", help="e1 운용점(3 Rule 창, 4 상시 TCN 창, 2 Rule-gated)")
    ap.add_argument("--arm-cycles", type=int, default=10)
    ap.add_argument("--file-sleep-us", type=int, default=1000, help="e6: 표본 450 개(한 tick 분량)마다 쉬는 시간 [us]")
    ap.add_argument("--out", default=None)
    ap.add_argument("--storage", default="/fs/microsd", help="보드의 저장 폴더(SITL 은 .)")
    ap.add_argument("--no-reboot", action="store_true", help="e4 에서 재부팅 대신 작업만 다시 띄움(SITL)")
    ap.add_argument("--e2-baseline", type=int, default=600, help="e2 기준선 길이 s")
    ap.add_argument("--steps", default=None, help="'all' 대신 이 단계만 이 순서로(예: check,e1,e1b,e5,e4 — 배터리 없이 USB 전원만으로 되는 단계)")
    ap.add_argument("--manual-reboot", action="store_true", help="재부팅 자리에서 콘솔 reboot 대신 사람이 USB·배터리를 뽑았다 꽂음(전원 차단)")
    ap.add_argument("--stop-log-at-end", action="store_true", help="끝나면 logger 를 멈춤(보드를 밤새 켜 둘 때 고속 로그가 SD 를 채우지 않게)")
    ap.add_argument("--reps", type=int, default=3, help="a·c: 9 사례를 몇 바퀴(Jetson 사례 측정과 같게 3)")
    ap.add_argument("--cases", default=None, help="a·c: 이 사례만(쉼표, 예: small,gap — SITL 시험용)")
    ap.add_argument("--idle-s", type=int, default=600, help="c: 대기 구간 길이 s(Jetson 과 같게 600)")
    ap.add_argument("--e6-limit", type=int, default=0, help="e6: 앞에서부터 이 표본 수만(SITL 시험용, 0 = 전부)")
    a = ap.parse_args()
    OPT.update(storage=a.storage, reboot=not a.no_reboot, e2_baseline=a.e2_baseline, manual_reboot=a.manual_reboot)
    if a.steps:
        bad = [s for s in a.steps.split(",") if s not in STEPS_ALL]
        if bad:
            ap.error(f"모르는 단계 {bad}")
    if a.step == "prep":
        prep()
        return 0
    if a.step == "prep_e5":                                         # e5 준비만(표 6 운용점이 바뀌었을 때 — 3 GB 조각 파일은 그대로)
        prep_e5(build_svc_host())
        return 0
    if not a.port:
        ap.error("--port 가 필요합니다(예: COM5)")
    out = Path(a.out) if a.out else ACTA / "results" / f"px4_board_{datetime.now():%m%d}" / f"session_{datetime.now():%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    res = {"started": datetime.now().isoformat(timespec="seconds"), "step": a.step, "steps_arg": a.steps,
           "manual_reboot": a.manual_reboot, "keep_awake": keep_awake()}
    with open(out / "session.log", "w", encoding="utf-8") as log:
        B = Board(a.port, a.baud, log)
        steps = a.steps.split(",") if a.steps else (STEPS_DEFAULT if a.step == "all" else [a.step])
        cases = a.cases.split(",") if a.cases else None
        try:
            if a.step != "check" and "check" not in steps:
                ensure_svc(B)
            for st in steps:
                B.say(f"===== {st}")
                t0 = time.time()
                if st == "check":
                    step_check(B, res)
                elif st == "e1":
                    step_e1(B, res, [int(v) for v in a.modes.split(",")])
                elif st == "e1b":
                    step_e1b(B, res)
                elif st == "e2":
                    prev = res.pop("e2", None)         # --steps 에 e2 가 두 번 있으면(예: e3 뒤 한 번 더) 첫 번째를 덮어쓰지 않게 두 번째는 e2_2 로
                    try:
                        step_e2(B, res)
                    finally:                           # 두 번째가 예외로 끝나도 첫 번째가 steps.json 에서 빠지지 않게
                        if prev is not None:
                            cur = res.pop("e2", None)
                            res["e2"] = prev
                            if cur is not None:
                                res["e2_2"] = cur
                elif st == "e3":
                    step_e3(B, res, a.arm_cycles)
                elif st == "a":
                    step_a(B, res, a.reps, cases)
                elif st == "c":
                    step_c(B, res, [int(v) for v in a.modes.split(",")], a.reps, cases, a.idle_s)
                elif st == "e6":
                    set_log(B, False)
                    step_e6(B, res, [int(v) for v in a.modes.split(",")], a.file_sleep_us, a.e6_limit)
                elif st == "e4":
                    set_log(B, False)
                    step_e4(B, res)
                elif st == "e5":
                    set_log(B, False)
                    step_e5(B, res)
                mins = res.setdefault("minutes", {})
                key = st if st not in mins else f"{st}_2"
                mins[key] = round((time.time() - t0) / 60, 1)
                if st != "check":                      # 단계가 끝날 때마다 top·free 한 번(스택 최고 수위가 단계 전체를 담게)
                    try:
                        res.setdefault("snapshot_after", {})[key] = ram_snap(B)
                    except Exception as e:
                        B.say(f"snapshot after {key} failed: {e}")
                (out / "steps.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        except Exception as e:                                    # 무인 실행: 원인을 기록하고 끝낸다
            res["error"] = f"{type(e).__name__}: {e}"
            B.say(f"STOPPED: {res['error']}")
        finally:
            if a.stop_log_at_end:
                try:
                    B.shell("logger stop", wait=3)
                    B.say("logger stopped")
                except Exception as e:
                    B.say(f"logger stop failed: {e}")
            (out / "steps.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
            B.say(f"results: {out}")
    fails = [k for k, v in res.items() if isinstance(v, dict) and v.get("pass") is False] + (["error"] if "error" in res else [])
    print("FAILED:", fails if fails else "none")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
