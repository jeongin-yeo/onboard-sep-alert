"""Generate the board test-vector headers px4_vectors.h and px4_vectors_demo.h by running the C core on the host and checking it against the Python core.

보드 시험 벡터 생성. code/mcu/core 코어를 호스트 gcc(-DSEP_MAX_BG_DAYS=1, 보드와 같은 상태 크기)로 돌린다.
  px4_vectors.h      사건 #58(2025-11) 앞뒤 구간, 2025-11-08 00:15 ~ 2025-11-14 00:00 UTC (576 tick), gated.
                     보드 코드(bench_logic.c)는 이 파일에서 TCN 입력 창(SV_ZWIN, SV_ZWIN_P)과 SV_MODE 만 쓴다.
  px4_vectors_demo.h 비행 시연 구간: 작은 사건 #11(본문 Fig. 3), 2022-07-09 00:15 ~ 2022-07-11 00:00 UTC (192 tick), gated.
                     보드의 판정 확인·시간 측정·섀도 재생도 이 구간을 쓴다.
                     경보가 걸렸다가 풀리는 것이 한 구간(1 s 에 tick 하나면 192 s)에 다 들어 있다. tick 시각은 첫 시각 + 15분 간격으로 계산(flash 절약).
  1) gen_host: 평가 기간 처음부터 구간 직전까지 돌린 상태(sep_save) + 구간 tick 의 입력·기대 상태·TCN 점수 + TCN 창 하나
  2) 기대값을 파이썬 코어 결과(results/core_window_1107/core_ticks_gated.parquet)와 tick 단위로 대조(상태 같음, 점수 차 ≤ 1e-6)
  3) host_test(같은 bench_logic.c 를 호스트에서) 로 벡터가 통과하는지 확인
Usage (from sem2/): python code/mcu/px4_sep_core_bench/gen_vectors.py
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
ACTA = (_EW / "sem2")
GCC = os.environ.get("GCC", "gcc")
WORK = HERE / "work"
T0, T1 = pd.Timestamp("2025-11-08 00:15", tz="UTC"), pd.Timestamp("2025-11-14 00:00", tz="UTC")
D0, D1 = pd.Timestamp("2022-07-09 00:15", tz="UTC"), pd.Timestamp("2022-07-11 00:00", tz="UTC")
TICK_MS = 900000
MODE = 2
STATE = {"NOMINAL": 0, "PRE_ALERT": 1, "ALERT": 2}
SEG = np.dtype([("t", "<i8"), ("x", "<f8"), ("thr", "<f8"), ("p", "<f8"), ("state", "i1"), ("ran", "u1"), ("bgu", "u1"), ("pad", "i1")])


def cc(out, *srcs, extra=()):
    cmd = [GCC, "-std=c99", "-O2", "-ffp-contract=off", "-DSEP_MAX_BG_DAYS=1", "-Wall", f"-I{CORE}", f"-I{HERE}", *extra, "-o", str(out),
           *map(str, srcs), "-lm"]
    subprocess.run(cmd, check=True)


def c_array(ctype, name, vals, fmt, per=8):
    rows = [", ".join(fmt(v) for v in vals[i:i + per]) for i in range(0, len(vals), per)]
    return f"static const {ctype} {name}[{len(vals)}] = {{\n  " + ",\n  ".join(rows) + "\n};\n"


def f32(v):
    return "NAN" if not np.isfinite(v) else f"{float(np.float32(v))!r}f"


def f64(v):
    return "NAN" if not np.isfinite(v) else repr(float(v))


def run_segment(gen, ref, a, b, tag):
    """gen_host 로 구간을 만들고 파이썬 기준과 대조한다. 반환: 저장 상태(bytes), 구간(구조 배열), TCN 창(z, p)."""
    st, sg, zw = WORK / f"state{tag}.bin", WORK / f"seg{tag}.bin", WORK / f"zwin{tag}.bin"
    t0, t1 = int(a.value // 10**6), int(b.value // 10**6)
    r = subprocess.run([str(gen), str(MODE), str(CORE / "work" / "ticks_in.bin"), str(t0), str(t1), str(st), str(sg), str(zw)],
                       capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    assert r.returncode == 0
    state = st.read_bytes()
    seg = np.fromfile(sg, dtype=SEG)
    zb = zw.read_bytes()
    z = np.frombuffer(zb[:160], dtype="<f4")
    zp = struct.unpack("<d", zb[160:168])[0]

    rr = ref.loc[seg["t"]]
    same_state = (rr.state.map(STATE).to_numpy() == seg["state"]).all()
    ran_py = np.isfinite(rr.score.to_numpy())
    same_ran = (ran_py == seg["ran"].astype(bool)).all()
    dp = np.nanmax(np.abs(rr.score.to_numpy()[ran_py] - seg["p"][ran_py])) if ran_py.any() else 0.0
    print(f"{a} ~ {b} vs python: state same {same_state}, ran same {same_ran}, max |dp| {dp:.2e}, ticks {len(seg)}, "
          f"ran {int(seg['ran'].sum())}, alert ticks {int((seg['state'] == 2).sum())}, bg updates {int(seg['bgu'].sum())}")
    assert same_state and same_ran and dp <= 1e-6
    return state, seg, z, zp


def main():
    WORK.mkdir(exist_ok=True)
    gen = WORK / "gen_host.exe"
    cc(gen, HERE / "gen_host.c", CORE / "sep_core.c", CORE / "sep_tcn.c")
    ref = pd.read_parquet(((_EW / "sem2/results/core_window_1107/core_ticks_gated.parquet"))).set_index("t_end_ms")   # 보드 gated 표의 기준 = 통일 결측 규칙 묶음(core_window_1107)

    # 1) 사건 #58 구간(TCN 입력 창 포함). 출력 형식을 바꾸지 않는다(다시 만들어도 파일이 같아야 한다)
    state, seg, z, zp = run_segment(gen, ref, T0, T1, "")
    h = ["/* px4_vectors.h -- gen_vectors.py 가 만듦(손으로 고치지 않음). 사건 #58 구간, gated, 기대값 = 파이썬 평가와 tick 단위로 같음. */",
         "#ifndef PX4_VECTORS_H", "#define PX4_VECTORS_H", "#include <math.h>", "#include <stdint.h>",
         f"#define SV_MODE {MODE}", f"#define SV_N {len(seg)}u", f"#define SV_STATE_N {len(state)}u",
         f"/* {T0} ~ {T1} */"]
    h.append(c_array("uint8_t", "SV_STATE", list(state), lambda v: str(v), 24))
    h.append(c_array("int64_t", "SV_T", list(seg["t"]), lambda v: f"{int(v)}LL", 6))
    h.append(c_array("double", "SV_X", list(seg["x"]), f64, 6))
    h.append(c_array("int8_t", "SV_STATE_EXP", list(seg["state"]), lambda v: str(int(v)), 32))
    h.append(c_array("uint8_t", "SV_RAN", list(seg["ran"]), lambda v: str(int(v)), 32))
    h.append(c_array("float", "SV_P_EXP", list(seg["p"]), f32, 6))
    h.append(c_array("float", "SV_ZWIN", list(z), f32, 6))
    h.append(f"static const double SV_ZWIN_P = {f64(zp)};")
    h.append("#endif")
    (HERE / "px4_vectors.h").write_text("\n".join(h) + "\n", encoding="utf-8")
    print("px4_vectors.h", (HERE / "px4_vectors.h").stat().st_size, "bytes")

    # 2) 비행 시연 구간(사건 #11): 경보 진입과 해제가 한 구간에 있어야 하고 시작과 끝은 NOMINAL 이어야 한다(되풀이 재생)
    dstate, dseg, _, _ = run_segment(gen, ref, D0, D1, "_demo")
    assert (np.diff(dseg["t"]) == TICK_MS).all() and len(dstate) == len(state)
    ds = dseg["state"]
    ent = np.flatnonzero((ds[1:] == 2) & (ds[:-1] != 2)) + 1
    rel = np.flatnonzero((ds[1:] != 2) & (ds[:-1] == 2)) + 1
    assert ds[0] == 0 and ds[-1] == 0 and len(ent) == 1 and len(rel) == 1, (ent, rel)
    print(f"demo: {len(dseg)} ticks, alert enters at tick {int(ent[0])}, released at tick {int(rel[0])}")
    d = ["/* px4_vectors_demo.h -- gen_vectors.py 가 만듦(손으로 고치지 않음). 비행 시연 구간 = 작은 사건 #11(본문 Fig. 3), gated,",
         "   기대값 = 파이썬 평가와 tick 단위로 같음. tick i 의 끝 시각 = SD_T0 + i * SD_DT (ms). */",
         "#ifndef PX4_VECTORS_DEMO_H", "#define PX4_VECTORS_DEMO_H", "#include <math.h>", "#include <stdint.h>",
         f"#define SD_N {len(dseg)}u", f"#define SD_STATE_N {len(dstate)}u", f"#define SD_T0 {int(dseg['t'][0])}LL", f"#define SD_DT {TICK_MS}LL",
         f"#define SD_ENTER {int(ent[0])}u   /* 경보에 들어가는 tick */", f"#define SD_RELEASE {int(rel[0])}u /* 경보가 풀린 첫 tick */",
         f"/* {D0} ~ {D1} */"]
    d.append(c_array("uint8_t", "SD_STATE", list(dstate), lambda v: str(v), 24))
    d.append(c_array("double", "SD_X", list(dseg["x"]), f64, 6))
    d.append(c_array("int8_t", "SD_STATE_EXP", list(dseg["state"]), lambda v: str(int(v)), 32))
    d.append(c_array("uint8_t", "SD_RAN", list(dseg["ran"]), lambda v: str(int(v)), 32))
    d.append(c_array("float", "SD_P_EXP", list(dseg["p"]), f32, 6))
    d.append("#endif")
    (HERE / "px4_vectors_demo.h").write_text("\n".join(d) + "\n", encoding="utf-8")
    print("px4_vectors_demo.h", (HERE / "px4_vectors_demo.h").stat().st_size, "bytes")

    ht = WORK / "host_test.exe"
    cc(ht, HERE / "host_test.c", HERE / "bench_logic.c", CORE / "sep_core.c", CORE / "sep_tcn.c")
    r = subprocess.run([str(ht)], capture_output=True, text=True)
    print(r.stdout.strip())
    assert r.returncode == 0


if __name__ == "__main__":
    main()
