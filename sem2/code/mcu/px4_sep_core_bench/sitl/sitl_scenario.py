"""Drive one sep_core_bench flight-procedure scenario in PX4 SITL over MAVLink and report PASS/FAIL against the expected actions and mode changes.

비행 절차(sep_core_bench flight)를 PX4 SITL(SIH 쿼드, 모의 비행)에서 시험한다. 보드·기체 없이 경보 → 모드 변경 경로를 확인.
run_sitl.sh 가 px4 를 띄운 뒤 이 스크립트를 부른다(WSL, pymavlink). 시나리오마다 기대한 동작 기록과 모드 변화를 확인하고 PASS/FAIL 을 낸다.

  mission_hold_resume  임무 비행 중 경보 → Hold, 해제 → 임무 재개(-x hold-resume)
  mission_hold         임무 비행 중 경보 → Hold, 해제 때는 알림만(-x hold)
  mission_land         임무 비행 중 경보 → Land(-x land). 해제 때는 알림만(착륙이 먼저 끝나면 절차가 거기서 끝남)
  pilot_override       경보로 Hold 가 된 뒤 조종사(여기서는 MAVLink)가 Return 으로 바꿈 → 해제 때 재개하지 않아야 함
  notify               경보·해제를 알리기만 함(-x notify), 모드는 그대로
  disarmed             무장하지 않은 지상(-g): 경보가 와도 명령을 보내지 않아야 함
  jitter               Hold 로 떠 있는 동안 A1 → B → C → A2 (동작 없음), ulog 는 flight_ulog.py 시험에 씀
  ground_arm           지상, 무장 안 함(-g -x arm): 경보에 시동(ARM) 명령 → 무장, 해제 때 시동 끄기(PX4 가 먼저 자동으로 끄면 알림만)
  auto_arm             'sep_core_bench auto arm': 로그 파라미터 맞춤 → 시간 측정 → A1 → B → C → A2, 결과가 sep/runNNN/ 에 남는지
  feed_arm             'sep_core_bench feed arm' + ../feed_counts.py: B 의 입력을 저장값이 아니라 MAVLink 로 받는다. 받은 값이 비트까지
                       같고, 판정이 같고, 경보에 시동이 걸리고, 결과가 sep/runNNN/feed.txt 에 남는지

Usage (run_sitl.sh 가 시나리오 작업 폴더에서 부름): python3 <sem2>/code/mcu/px4_sep_core_bench/sitl/sitl_scenario.py <scenario> <px4 bin dir> [B 주기 ms, 기본 250]
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import glob
import os
import re
import subprocess
import sys
import time

from pymavlink import mavutil

SCEN, BIN = sys.argv[1], sys.argv[2]
PERIOD = int(sys.argv[3]) if len(sys.argv) > 3 else 250
MAIN = {1: "MANUAL", 2: "ALTCTL", 3: "POSCTL", 4: "AUTO", 5: "ACRO", 6: "OFFBOARD", 7: "STAB"}
SUB = {1: "READY", 2: "TAKEOFF", 3: "LOITER", 4: "MISSION", 5: "RTL", 6: "LAND"}
# SD_ENTER, SD_RELEASE, SD_N of the demo segment, read from px4_vectors_demo.h (the header the firmware is built with)
_demo = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "px4_vectors_demo.h"), encoding="utf-8").read()
ENTER, RELEASE, NTICK = (int(re.search(rf"#define {k} (\d+)u", _demo).group(1)) for k in ("SD_ENTER", "SD_RELEASE", "SD_N"))


def cli(*a):
    r = subprocess.run([f"{BIN}/px4-sep_core_bench", *a], capture_output=True, text=True, timeout=30)
    return r.stdout + r.stderr


def mode_name(cm):
    m, s = (cm >> 16) & 0xFF, (cm >> 24) & 0xFF
    return f"{MAIN.get(m, m)}.{SUB.get(s, s)}" if m == 4 else str(MAIN.get(m, m))


class Link:
    def __init__(self):
        self.m = mavutil.mavlink_connection("udpin:0.0.0.0:14540", source_system=255)
        self.m.wait_heartbeat(timeout=30)
        self.mode, self.armed, self.t0 = None, False, time.time()
        self.t_hb = 0.0
        self.modes, self.texts = [], []
        self.lat = self.lon = None

    def pump(self, dur):
        end = time.time() + dur
        while time.time() < end:
            if time.time() - self.t_hb >= 1.0:                 # 지상국 heartbeat: PX4 는 지상국이 붙어 있을 때만 STATUSTEXT 를 보낸다
                self.m.mav.heartbeat_send(6, 8, 0, 0, 0)
                self.t_hb = time.time()
            msg = self.m.recv_match(blocking=True, timeout=0.2)
            if msg is None:
                continue
            t = msg.get_type()
            if t == "HEARTBEAT" and msg.get_srcComponent() == 1:
                name, armed = mode_name(msg.custom_mode), bool(msg.base_mode & 128)
                if (name, armed) != (self.mode, self.armed):
                    self.mode, self.armed = name, armed
                    self.modes.append((round(time.time() - self.t0, 1), name, armed))
                    print(f"  [{time.time() - self.t0:6.1f}] mode {name} armed {armed}", flush=True)
            elif t == "STATUSTEXT":
                self.texts.append((round(time.time() - self.t0, 1), msg.text))
                if "SEP" in msg.text:
                    print(f"  [{time.time() - self.t0:6.1f}] text: {msg.text}", flush=True)
            elif t == "GLOBAL_POSITION_INT":
                self.lat, self.lon = msg.lat, msg.lon

    def cmd(self, command, *p):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(self.m.target_system, 1, command, 0, *p)

    def set_mode(self, main, sub=0):
        self.cmd(176, 1, main, sub)

    def upload_square(self, side_m=70.0, alt=15.0, laps=3):
        while self.lat is None:
            self.pump(0.5)
        dlat = int(side_m / 111320.0 * 1e7)
        dlon = int(side_m / (111320.0 * 0.68) * 1e7)          # SIH 기본 위치(위도 약 47도)
        corners = [(0, 0), (dlat, 0), (dlat, dlon), (0, dlon)]
        items = [(22, self.lat, self.lon)] + [(16, self.lat + a, self.lon + b) for _ in range(laps) for a, b in corners[1:] + corners[:1]]
        self.m.mav.mission_count_send(self.m.target_system, 1, len(items), 0)
        sent = 0
        end = time.time() + 20
        while time.time() < end:
            msg = self.m.recv_match(type=["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"], blocking=True, timeout=1)
            if msg is None:
                continue
            if msg.get_type() == "MISSION_ACK":
                assert msg.type == 0, f"mission rejected {msg.type}"
                print(f"  mission uploaded: {len(items)} items", flush=True)
                return
            c, la, lo = items[msg.seq]
            self.m.mav.mission_item_int_send(self.m.target_system, 1, msg.seq, 6, c, 0, 1, 0, 2.0, 0, float("nan"), la, lo, alt, 0)
            sent += 1
        raise RuntimeError("mission upload timed out")

    def arm(self):
        for _ in range(10):
            self.cmd(400, 1)
            self.pump(1.0)
            if self.armed:
                return
        raise RuntimeError("arming failed: " + "; ".join(t for _, t in self.texts[-5:]))


def events(status):
    return [(int(a), int(b)) for a, b in re.findall(r"event \d+: phase \w+ pass \d+ tick (\d+) code (-?\d+)", status)]


def wait_phase(link, name, timeout):
    end = time.time() + timeout
    while time.time() < end:
        link.pump(2.0)
        s = cli("flight", "status")
        if re.search(rf"phase {name}\b", s):
            return s
    return cli("flight", "status")


def feed_scenario():
    """'sep_core_bench feed arm' + feed_counts.py: B 의 입력을 MAVLink 로 받아도 192 tick 이 저장값과 비트까지 같고 판정이 같으며 시동이 걸리는지."""
    ok, why = True, []

    def expect(cond, text):
        nonlocal ok
        if not cond:
            ok = False
            why.append(text)

    s1 = cli("feed", "arm", "-t", "10")
    print(s1)
    if "reboot" in s1:                                         # 로그 파라미터를 바꾼 첫 실행(모의 비행에서는 재부팅 없이 다시 실행)
        s1 = cli("feed", "arm", "-t", "10")
        print(s1)
    expect("flight plan started" in s1, "feed did not start")
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run([sys.executable, os.path.join(here, "..", "feed_counts.py"), "--port", "udpin:0.0.0.0:14540", "--no-shell", "--rate", "4",
                        "--base", "10", "--blind", "40"], capture_output=True, text=True, timeout=400)
    print(r.stdout[-2500:], r.stderr[-1500:])
    expect(r.returncode == 0, f"feed_counts.py exit {r.returncode}")
    runs = sorted(glob.glob("sep/run*"))
    p = open(runs[-1] + "/feed.txt").read() if runs and os.path.exists(runs[-1] + "/feed.txt") else ""
    print("--- feed.txt")
    print(p)
    expect(f"input ticks {NTICK} same {NTICK} " in p and " lost 0" in p and "TIMEOUT" not in p, "input line")
    expect(re.search(r"\bB\s+[\d.]+ s\s+ticks " + str(NTICK) + r"\s+differ 0\s+errors 0", p) is not None, "B: tick count or differ/errors")
    ev = events(p)
    expect(ev in ([(ENTER, 6), (RELEASE, 7)], [(ENTER, 6), (RELEASE, 5)]), f"events {ev}")
    print(cli("auto", "restore"))
    print(f"RESULT {SCEN}: {'PASS' if ok else 'FAIL ' + '; '.join(why)}")
    sys.exit(0 if ok else 1)


def main():
    if SCEN == "feed_arm":                                     # 이 시나리오는 feed_counts.py 가 MAVLink 포트를 쓴다
        feed_scenario()
    L = Link()
    L.pump(3.0)
    ok, why = True, []

    def expect(cond, text):
        nonlocal ok
        if not cond:
            ok = False
            why.append(text)

    def seq():                                                 # 무장 중의 모드 순서(같은 모드가 이어지면 하나로)
        out = []
        for _, n, a in L.modes:
            if a and (not out or out[-1] != n):
                out.append(n)
        return out

    if SCEN == "ground_arm":
        print(cli("flight", "start", "-g", "-t", "0", "-p", str(PERIOD), "-x", "arm"))
        s = wait_phase(L, "DONE", 60 + NTICK * PERIOD / 1000.0)
        ev = events(s)
        expect(ev in ([(ENTER, 6), (RELEASE, 7)], [(ENTER, 6), (RELEASE, 5)]), f"events {ev}")
        expect(any(a for _, _, a in L.modes), "never armed")
        lat = re.search(r"code 6 \(armed\), state change ([\d.]+) ms", s)
        expect(lat is not None and float(lat.group(1)) < 1000, "arm latency missing")
    elif SCEN == "auto_arm":
        s1 = cli("auto", "arm", "-t", "5")
        print(s1)
        if "reboot" in s1:                                     # 로그 파라미터를 바꾼 첫 실행(모의 비행에서는 재부팅 없이 다시 실행)
            expect(os.path.exists("sep/params_before.txt"), "params_before.txt missing")
            s1 = cli("auto", "arm", "-t", "5")
            print(s1)
        expect("verification passed" in s1, "bench did not pass")
        s = wait_phase(L, "DONE", 15 + NTICK + 60)
        runs = sorted(glob.glob("sep/run*"))
        expect(len(runs) > 0, "no run folder")
        if runs:
            b = open(runs[-1] + "/bench.txt").read() if os.path.exists(runs[-1] + "/bench.txt") else ""
            p = open(runs[-1] + "/plan.txt").read() if os.path.exists(runs[-1] + "/plan.txt") else ""
            print("--- bench.txt")
            print(b)
            print("--- plan.txt")
            print(p)
            expect("verification passed" in b and "tick_tcn" in b, "bench.txt incomplete")
            expect("code 6 (armed)" in p and re.search(r"\bB\s+[\d.]+ s\s+ticks 192\s+differ 0\s+errors 0", p) is not None, "plan.txt incomplete")
            expect(all(re.search(rf"^\s+{k}\s+[\d.]+ s", p, re.M) for k in ("A1", "B", "C", "A2")), "plan.txt phases")
        print(cli("auto", "restore"))
        expect(not os.path.exists("sep/params_before.txt"), "restore did not remove the saved values")
    elif SCEN == "disarmed":
        print(cli("flight", "start", "-g", "-t", "0", "-p", "100", "-x", "hold"))
        s = wait_phase(L, "DONE", 60)
        expect(events(s) == [(ENTER, -1), (RELEASE, 5)], f"events {events(s)}")
    elif SCEN == "jitter":
        print(cli("flight", "start", "-t", "20", "-p", str(PERIOD), "-d", "5", "-c"))
        L.cmd(22, 0, 0, 0, float("nan"), float("nan"), float("nan"), float("nan"))      # NAV_TAKEOFF → 이륙 뒤 Hold
        L.arm()
        s = wait_phase(L, "DONE", 60 + 60 + NTICK * PERIOD / 1000.0 + 40)
        expect("ended early" not in s and len(re.findall(r"^.*\b(A1|B|C|A2)\s+\d", s, re.M)) == 4, "phases A1 B C A2 not all present")
        expect(events(s) == [], f"events {events(s)}")
    else:
        act = {"mission_hold_resume": "hold-resume", "mission_hold": "hold", "mission_land": "land", "pilot_override": "hold-resume",
               "notify": "notify"}[SCEN]
        L.upload_square()
        print(cli("flight", "start", "-t", "0", "-p", str(PERIOD), "-d", "5", "-x", act))
        L.set_mode(4, 4)
        L.pump(1.0)
        L.arm()
        if SCEN == "pilot_override":
            end = time.time() + 120
            while time.time() < end and not (L.armed and L.mode == "AUTO.LOITER"):   # 경보로 Hold 가 될 때까지
                L.pump(0.5)
            L.pump(3.0)
            L.set_mode(4, 5)                                   # 조종사 개입: Return
        s = wait_phase(L, "DONE", 30 + NTICK * PERIOD / 1000.0 + 60)
        ev, tail = events(s), seq()
        if SCEN == "mission_hold_resume":
            expect(ev == [(ENTER, 1), (RELEASE, 3)], f"events {ev}")
            expect(tail[:3] == ["AUTO.MISSION", "AUTO.LOITER", "AUTO.MISSION"], f"modes {tail}")
        elif SCEN == "mission_hold":
            expect(ev == [(ENTER, 1), (RELEASE, 5)], f"events {ev}")
            expect(tail[:2] == ["AUTO.MISSION", "AUTO.LOITER"] and "AUTO.MISSION" not in tail[2:], f"modes {tail}")
        elif SCEN == "mission_land":
            expect(ev in ([(ENTER, 2)], [(ENTER, 2), (RELEASE, 5)]), f"events {ev}")
            expect(tail[:2] == ["AUTO.MISSION", "AUTO.LAND"] and "AUTO.LOITER" not in tail, f"modes {tail}")
        elif SCEN == "pilot_override":
            expect(ev == [(ENTER, 1), (RELEASE, -4)], f"events {ev}")
            expect(tail[:3] == ["AUTO.MISSION", "AUTO.LOITER", "AUTO.RTL"] and "AUTO.MISSION" not in tail[3:], f"modes {tail}")
        elif SCEN == "notify":
            expect(ev == [(ENTER, 4), (RELEASE, 5)], f"events {ev}")
            expect("AUTO.LOITER" not in tail, f"modes {tail}")
            expect(sum("SEP alert" in t for _, t in L.texts) == 1 and sum("SEP all clear" in t for _, t in L.texts) == 1, "status texts")
    s = cli("flight", "status")
    print(s)
    nt = r"\d+" if SCEN == "mission_land" else str(NTICK)       # Land 는 착륙하면 B 가 일찍 끝난다
    expect(re.search(r"\bB\s+[\d.]+ s\s+ticks " + nt + r"\s+differ 0\s+errors 0", s) is not None, "B: tick count or differ/errors")
    if L.armed:                                                # 착륙시키고 끝냄
        L.cmd(21)
        end = time.time() + 90
        while time.time() < end and L.armed:
            L.pump(1.0)
    cli("flight", "stop")
    print("modes:", L.modes)
    print(f"RESULT {SCEN}: {'PASS' if ok else 'FAIL ' + '; '.join(why)}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
