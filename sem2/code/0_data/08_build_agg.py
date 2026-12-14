"""Pre-build the 15-minute aggregate cache (all 22 MEPED channels) of one satellite from its L1a Parquet files.

15분 집계 단계를 따로 돌리는 입구.
집계 캐시(data/cache_agg/<sat>/<sat>_<채널>_15min.parquet)는 poes_io.load_agg 가 처음 부를 때 만들지만, 처음부터 다시 돌릴 때
여러 작업자가 같은 캐시를 동시에 만들지 않도록 위성 하나의 22 채널을 먼저 만든다. 기준 채널(zero_frame, omni_p6)을 먼저 만든다.
캐시가 이미 있고 서명(코어·입력)이 같으면 그대로 둔다.
Usage (from sem2/): python code/0_data/08_build_agg.py --sat metop03
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import poes_io  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sat", required=True)
    a = ap.parse_args()
    chans = [poes_io.nc_var_to_channel(v) for v in poes_io.DEFAULT_L1A_VARS if "_cps_" in v]
    z = poes_io.zero_frame_channel(None)
    for ch in ([z] if z else []) + [c for c in chans if c != z]:
        t0 = time.time()
        d = poes_io.load_agg(a.sat, ch)
        print(f"{a.sat} {ch}: {len(d)} bins, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
