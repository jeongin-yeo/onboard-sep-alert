"""Send the demo segment's 15-minute count rates to the board over MAVLink, standing in for the particle detector.

검출기 자리에 선 컴퓨터: 시연 구간(작은 사건 #11, 192 tick)의 15분 평균 계수율을 MAVLink 로 보드에 보낸다.
보드의 'sep_core_bench feed' 가 그것을 받아 한 tick 씩 판정한다(저장된 값을 재생하지 않음). README_px4.md '바깥 입력'.

보내는 것: DEBUG_FLOAT_ARRAY, name "sep_in", array_id = 구간 tick 번호, data[0..2] = double 64비트를 22·21·21 비트로 나눈 정수
          (float 는 2^24 미만 정수를 정확히 싣는다 → 보드가 받은 값은 보낸 값과 비트까지 같다).
순서:     보드가 B 단계에 들어가며 내는 글 "SEP feed: ready" 를 보면 tick 0 부터 1초에 하나씩 보낸다. 글을 못 보면 --blind 초 뒤부터 보낸다.
          "SEP bench finished" 를 보거나 구간을 다 보내고 기다림이 끝나면 멈춘다.

Usage (from sem2/). 실제 보드(Windows, QGroundControl 을 닫고 — COM 포트를 같이 쓸 수 없다):
    python code/mcu/px4_sep_core_bench/feed_counts.py --port COM5 --arm          # 셸 명령 'sep_core_bench feed arm' 도 이 스크립트가 MAVLink 로 넣는다
    python code/mcu/px4_sep_core_bench/feed_counts.py --port COM5 --no-shell     # 명령은 이미 넣었고 보내기만
모의 비행(WSL, sitl/run_sitl.sh 가 부름):
    python3 code/mcu/px4_sep_core_bench/feed_counts.py --port udpin:0.0.0.0:14540 --no-shell
필요: pip install pymavlink pyserial
** --arm 은 경보 때 시동을 건다. 프로펠러를 반드시 떼고 쓴다. **
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import argparse
import os
import re
import struct
import sys
import time

from pymavlink import mavutil

HERE = os.path.dirname(os.path.abspath(__file__))
SHELL = 10                                     # SERIAL_CONTROL_DEV_SHELL


def segment():
    """px4_vectors_demo.h 의 SD_X(보드에 저장된 것과 같은 기록). 보드는 받은 값이 이것과 비트까지 같은지 센다."""
    s = open(os.path.join(HERE, "px4_vectors_demo.h"), encoding="utf-8").read()
    n = int(re.search(r"#define SD_N (\d+)u", s).group(1))
    body = re.search(r"static const double SD_X\[\d+\] = \{(.*?)\};", s, re.S).group(1)
    x = [float("nan") if v.strip() == "NAN" else float(v) for v in body.replace("\n", " ").split(",") if v.strip()]
    assert len(x) == n, (len(x), n)
    return x


def chunks(x):
    b = struct.unpack("<Q", struct.pack("<d", x))[0]
    return float(b & 0x3FFFFF), float((b >> 22) & 0x1FFFFF), float(b >> 43)


class Board:
    def __init__(self, port, baud, log):
        self.m = mavutil.mavlink_connection(port, baud=baud, source_system=255)
        self.log, self.t0, self.t_hb, self.texts, self.shell_out = log, time.time(), 0.0, [], ""
        end = time.time() + 30
        while self.m.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0) is None:   # USB: heartbeat 를 받아야 보드가 MAVLink 를 켠다
            self.beat()
            if time.time() > end:
                raise RuntimeError("no heartbeat from the board (port? is QGroundControl still open?)")
        self.say(f"connected: system {self.m.target_system}")

    def say(self, text):
        line = f"[{time.time() - self.t0:7.2f}] {text}"
        print(line, flush=True)
        self.log.write(line + "\n")
        self.log.flush()

    def beat(self):
        if time.time() - self.t_hb >= 1.0:                     # 지상국 heartbeat: 있어야 보드가 STATUSTEXT 를 보낸다
            self.m.mav.heartbeat_send(6, 8, 0, 0, 0)
            self.t_hb = time.time()

    def pump(self, dur):
        """dur 초 동안 받는다. 그동안 본 STATUSTEXT 글의 목록을 돌려준다."""
        seen, end = [], time.time() + dur
        while True:
            self.beat()
            left = end - time.time()
            if left <= 0:
                return seen
            msg = self.m.recv_match(type=["STATUSTEXT", "SERIAL_CONTROL"], blocking=True, timeout=min(left, 0.05))
            if msg is None:
                continue
            if msg.get_type() == "STATUSTEXT":
                seen.append(msg.text)
                self.texts.append(msg.text)
                self.say(f"board: {msg.text}")
            elif msg.count:
                self.shell_out += bytes(msg.data[:msg.count]).decode("utf-8", "replace")

    def shell(self, cmd, wait=3.0):
        """MAVLink 셸(SERIAL_CONTROL)로 NSH 명령 한 줄. 나온 글을 돌려준다(PX4 Tools/mavlink_shell.py 와 같은 방식)."""
        self.shell_out = ""
        b = (cmd + "\n").encode()
        flags = mavutil.mavlink.SERIAL_CONTROL_FLAG_EXCLUSIVE | mavutil.mavlink.SERIAL_CONTROL_FLAG_RESPOND
        while b:
            part, b = b[:70], b[70:]
            self.m.mav.serial_control_send(SHELL, flags, 0, 0, len(part), list(part) + [0] * (70 - len(part)))
        end = time.time() + wait
        while time.time() < end:
            self.m.mav.serial_control_send(SHELL, flags, 0, 0, 0, [0] * 70)   # 읽을 것이 있으면 달라는 빈 요청
            self.pump(0.2)
        out = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", self.shell_out)
        for line in out.splitlines():
            if line.strip():
                self.say(f"shell: {line.rstrip()}")
        return out

    def send_tick(self, i, x):
        a, b, c = chunks(x)
        self.m.mav.debug_float_array_send(int(time.time() * 1e6), b"sep_in", i, [a, b, c] + [0.0] * 55)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="COM5, /dev/ttyACM0, udpin:0.0.0.0:14540 ...")
    ap.add_argument("--baud", type=int, default=57600)
    ap.add_argument("--rate", type=float, default=1.0, help="1초에 보내는 tick 수(기본 1 = 실제 15분을 1초에)")
    ap.add_argument("--arm", action="store_true", help="경보 때 시동(ARM) 시험. 프로펠러를 반드시 뗄 것")
    ap.add_argument("--base", type=int, default=30, help="앞뒤 기준선 길이 s (보드 명령의 -t)")
    ap.add_argument("--no-shell", action="store_true", help="보드 명령은 이미 넣었음: 보내기만 한다")
    ap.add_argument("--blind", type=float, default=0.0, help="ready 글을 이만큼(s) 기다려도 못 보면 그냥 보내기 시작(0 = 계속 기다림)")
    ap.add_argument("--out", default="feed_pc_log.txt", help="이 컴퓨터에 남기는 기록")
    a = ap.parse_args()
    x = segment()
    with open(a.out, "w", encoding="utf-8") as log:
        B = Board(a.port, a.baud, log)
        B.say(f"segment: {len(x)} ticks from px4_vectors_demo.h, {a.rate:g} tick/s")
        if not a.no_shell:
            cmd = f"sep_core_bench feed{' arm' if a.arm else ''} -t {a.base}"
            out = B.shell(cmd)
            if "reboot the board" in out:
                B.say("logging parameters were changed: reboot the board (unplug and plug USB), then run this script again")
                return 2
            if "results in" not in out and "flight plan started" not in out:
                B.say("the command did not start (see the shell lines above). If nothing was printed, start it in the QGC MAVLink console "
                      "('sep_core_bench feed arm'), close QGC and run this script with --no-shell")
                return 1
        # B 단계의 "ready" 를 기다린다
        t_wait = time.time()
        while not any("SEP feed: ready" in t for t in B.texts):
            B.pump(0.2)
            if a.blind > 0 and time.time() - t_wait > a.blind:
                B.say("no 'ready' text seen: sending anyway (--blind)")
                break
            if time.time() - t_wait > a.base + 120:
                B.say("gave up: the board never reported 'SEP feed: ready'")
                return 1
        period, t_next = 1.0 / a.rate, time.time()
        for i, v in enumerate(x):
            B.send_tick(i, v)
            if i in (0, len(x) - 1) or i % 32 == 0:
                B.say(f"sent tick {i} x = {v!r}")
            t_next += period
            B.pump(max(0.0, t_next - time.time()))
        B.say("segment sent, waiting for the board to finish")
        end = time.time() + a.base + 60
        while time.time() < end and not any("SEP bench finished" in t for t in B.texts):
            B.pump(0.5)
        done = any("SEP bench finished" in t for t in B.texts)
        if not a.no_shell:
            B.shell("sep_core_bench flight status", wait=4.0)
        B.say("done" if done else "the board did not report the end (check 'sep_core_bench flight status')")
        return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
