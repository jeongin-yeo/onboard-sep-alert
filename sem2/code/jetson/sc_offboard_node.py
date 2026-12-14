"""ROS 2 SC node: turns the tick decisions on /sep_alert into PX4 Offboard commands (arm, land, disarm) and logs command timing.

sc_offboard_node.py -- SC 노드: /sep_alert 의 tick 판정으로 드론 운용 모드를 바꾼다(PX4 Offboard).

SC 상태기계: IDLE/TRACKING/HOLD/LANDING, PRE_ALERT 선행 스트림, 에피소드당 1회 OFFBOARD+ARM, 착륙 뒤 DISARM, 재ARM 가드.
SC 는 현재 tick 판정만 쓴다: 분류기를 거친 ALERT 판정은 AP 노드(코어 actionpoint)가 그 tick 의 AI 판정으로 내리고,
  SC 는 /sep_alert 의 phase = "decision" 메시지만 쓴다(마지막으로 받은 /ai_verdict 확률은 이전 tick 의 것일 수 있어 쓰지 않는다).
  AI 판정을 SC 가 따로 보관하지 않으며(/ai_verdict 구독 없음), 이미 처리한 tick 보다 이르거나 같은 tick 의 메시지는 버린다.
기록(경보 시각): event_log.csv 에 tick 시각(bin 종료), bin 확정 시각, 판정 시각(AP 발행 벽시계), 명령 송신 시각(벽시계).
PASSIVE(기본, dry-run): 명령은 기록만 하고 PX4 로 보내지 않는다. no_px4: px4_msgs 없이 판정·기록만(개발 PC 리허설).
값: HOLD 3 s, 재ARM 가드 1 s, 착륙 확인 대기 20 s, 호버 고도 1.5 m.

벤치 시동 모드(bench_arm:=true): 보드 안 모듈(code/mcu/px4_sep_core_bench, sep_core_bench feed arm)과 같은 동작·같은 단계 경계로
경보 → 시동 시간을 잰다(하드웨어 사이 비교). 경보가 켜지는 tick 의 판정을 받으면 그 자리에서(타이머·OFFBOARD·설정값 없이) 보통의 ARM
명령 하나, 경보가 풀리면 DISARM 하나. 프로펠러는 뗀다. 기록 bench_log.csv(행 = 명령 하나):
  t_sample_rx(그 tick 의 마지막 표본을 받은 때) · t_decision(AP 노드가 판정을 낸 때) · t_sc_rx(이 노드가 판정을 받은 때) · t_cmd(명령 발행) ·
  ack_rx·status_rx(이 노드가 수락·무장 상태를 받은 때, 벽시계 s) · px4_ack_ts·px4_status_ts(PX4 시각 us: commander 가 낸 때) ·
  timesync estimated_offset·round_trip_time(PX4 /fmu/out/timesync_status, 분석에서 PX4 시각을 이 컴퓨터 시각으로 바꿈)
보드 쪽과 짝: 판정 → 명령 발행 · 명령 → commander 수락 · 판정 → vehicle_status 무장 · 판정 → 동작 쪽이 무장을 봄.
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
import time

import _node_common as nc

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
except ImportError:
    rclpy = None

    class Node:                            # type: ignore
        pass

try:
    from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLandDetected, VehicleStatus
    try:
        from px4_msgs.msg import TimesyncStatus, VehicleCommandAck
    except ImportError:                                   # 벤치 모드에만 필요
        TimesyncStatus = VehicleCommandAck = None
    _HAVE_PX4 = True
except ImportError:
    _HAVE_PX4 = False

CMD_DO_SET_MODE = 176              # VEHICLE_CMD_DO_SET_MODE (MAVLink)
CMD_COMPONENT_ARM_DISARM = 400     # VEHICLE_CMD_COMPONENT_ARM_DISARM
CMD_NAV_LAND = 21                  # VEHICLE_CMD_NAV_LAND
HOLD_DURATION_SEC = 3.0            # ALERT 가 풀린 뒤 HOLD 로 머무는 기준 시간 [s](IDLE 복귀는 이 값의 2배 뒤)
MIN_REARM_INTERVAL_SEC = 1.0       # DISARM 뒤 다시 ARM 하기까지 최소 간격 [s]
LAND_TIMEOUT_SEC = 20.0            # 착륙 확인을 기다리는 상한 [s]
HOVER_ALT_M = 1.5                  # 호버 고도 [m](NED z = −1.5)
STATUS_TOPIC = "/fmu/out/vehicle_status_v1"     # Jetson 에서 확인한 토픽 이름

STATE_IDLE, STATE_TRACKING, STATE_HOLD, STATE_LANDING = "IDLE", "TRACKING", "HOLD", "LANDING"
AP_NOMINAL, AP_PRE_ALERT, AP_ALERT = "NOMINAL", "PRE_ALERT", "ALERT"


class ScFsmCore:
    """SC 상태기계(rclpy·px4_msgs 무관). AI 판정(확률)은 보관하지 않는다."""

    def __init__(self, hold_duration_sec=HOLD_DURATION_SEC, passive=True, min_rearm_interval_sec=MIN_REARM_INTERVAL_SEC,
                 land_before_disarm=True, land_timeout_sec=LAND_TIMEOUT_SEC):
        self.hold_duration_sec = hold_duration_sec
        self.passive = passive
        self.min_rearm_interval_sec = min_rearm_interval_sec
        self.land_before_disarm = land_before_disarm
        self.land_timeout_sec = land_timeout_sec
        self.state = STATE_IDLE
        self.pre_streaming = False
        self.offboard_setpoint_counter = 0
        self.last_alert_time = 0.0
        self.last_t_end_ms = None          # 처리한 마지막 tick(이보다 이르거나 같은 판정은 버림)
        self.command_sent_this_episode = False
        self.last_disarm_time = None
        self.land_deadline = None
        self.commands_sent: list = []
        self.commands_suppressed: list = []
        self.n_stale_dropped = 0

    def _emit_cmd(self, name, events):
        (self.commands_suppressed if self.passive else self.commands_sent).append(name)
        events.append(name)

    def on_decision(self, msg: dict, now: float) -> list:
        """/sep_alert phase = "decision" 1개. 현재 tick 판정만 쓴다."""
        if msg.get("phase") != nc.PHASE_DECISION:
            return []
        t = int(msg["t_end_ms"])
        if self.last_t_end_ms is not None and t <= self.last_t_end_ms:
            self.n_stale_dropped += 1
            return ["STALE_DECISION_DROPPED"]
        self.last_t_end_ms = t
        ap_state = msg["ap_state"]
        if ap_state in (AP_PRE_ALERT, AP_ALERT):
            self.last_alert_time = now
        events = []
        if ap_state == AP_PRE_ALERT:
            if not self.pre_streaming:
                self.pre_streaming = True
                events.append("PRE_ALERT_PRESTREAM")
        elif ap_state == AP_ALERT:
            self.pre_streaming = True
            if self.state in (STATE_IDLE, STATE_HOLD):
                self.state = STATE_TRACKING
                events.append("ALERT_TRIGGER")
                self.command_sent_this_episode = False
            elif self.state == STATE_LANDING:
                events.append("ALERT_DURING_LANDING_IGNORED")
        elif ap_state == AP_NOMINAL:
            self.pre_streaming = False
            if self.state == STATE_TRACKING:
                events.append("ALERT_CLEARED")
                if self.command_sent_this_episode:
                    if self.land_before_disarm:
                        self.state = STATE_LANDING
                        self.land_deadline = now + self.land_timeout_sec
                        self._emit_cmd("LAND_CMD", events)
                    else:
                        self._emit_cmd("DISARM_CMD", events)
                        self.last_disarm_time = now
                        self.state = STATE_HOLD
                else:
                    self.state = STATE_HOLD
                self.command_sent_this_episode = False
        return events

    def on_land_detected(self, landed: bool, now: float) -> list:
        events = []
        if landed and self.state == STATE_LANDING:
            events.append("LANDED_CONFIRMED")
            self._emit_cmd("DISARM_CMD", events)
            self.last_disarm_time = now
            self.state = STATE_HOLD
            self.last_alert_time = now
        return events

    def tick_control(self, now: float) -> list:
        """10 Hz 제어 루프 1회."""
        events = []
        if self.state == STATE_IDLE:
            self.offboard_setpoint_counter = self.offboard_setpoint_counter + 1 if self.pre_streaming else 0
        elif self.state == STATE_TRACKING:
            if self.offboard_setpoint_counter >= 10 and not self.command_sent_this_episode:
                if self.last_disarm_time is None or now - self.last_disarm_time >= self.min_rearm_interval_sec:
                    for name in ("OFFBOARD_MODE_CMD", "ARM_CMD"):
                        self._emit_cmd(name, events)
                    self.command_sent_this_episode = True
                else:
                    events.append("ARM_REARM_GUARD_SUPPRESS")
            self.offboard_setpoint_counter += 1
        elif self.state == STATE_HOLD:
            if now - self.last_alert_time > self.hold_duration_sec * 2:
                self.state = STATE_IDLE
                self.offboard_setpoint_counter = 0
                self.pre_streaming = False
                self.command_sent_this_episode = False
                events.append("HOLD_TIMEOUT")
        elif self.state == STATE_LANDING:
            if self.land_deadline is not None and now >= self.land_deadline:
                events.append("LAND_TIMEOUT")
                self._emit_cmd("DISARM_CMD", events)
                self.last_disarm_time = now
                self.state = STATE_HOLD
                self.last_alert_time = now
        return events


class BenchArmCore:
    """벤치 시동(보드 모듈 feed arm 과 같은 규칙): 경보가 켜지는 tick → ARM, 풀리는 tick → 우리가 건 시동이면 DISARM. rclpy 무관(시험용)."""

    def __init__(self):
        self.prev = AP_NOMINAL
        self.armed_by_us = False
        self.last_t_end_ms = None

    def on_decision(self, msg: dict) -> str | None:
        if msg.get("phase") != nc.PHASE_DECISION:
            return None
        t = int(msg["t_end_ms"])
        if self.last_t_end_ms is not None and t <= self.last_t_end_ms:
            return None
        self.last_t_end_ms = t
        st, prev = msg["ap_state"], self.prev
        self.prev = st
        if st == AP_ALERT and prev != AP_ALERT and not self.armed_by_us:
            self.armed_by_us = True
            return "ARM_CMD"
        if st != AP_ALERT and prev == AP_ALERT and self.armed_by_us:
            self.armed_by_us = False
            return "DISARM_CMD"
        return None


class ScOffboardNode(Node):
    def __init__(self):
        super().__init__("sc_offboard_node")
        for k, v in (("result_dir", "."), ("passive", True), ("no_px4", False), ("land_before_disarm", True),
                     ("status_topic", STATUS_TOPIC), ("bench_arm", False)):
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value
        self.no_px4 = bool(g("no_px4"))
        if not self.no_px4 and not _HAVE_PX4:
            raise RuntimeError("px4_msgs 없음: PX4 연결 환경에서 실행하거나 no_px4:=true")
        self.core = ScFsmCore(passive=bool(g("passive")), land_before_disarm=bool(g("land_before_disarm")))
        self.bench = BenchArmCore() if bool(g("bench_arm")) else None
        self.last_msg = {}
        self.alert_sub = self.create_subscription(String, nc.TOPIC_ALERT, self.on_alert, nc.QOS_DEPTH)
        if not self.no_px4:
            qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
            self.create_subscription(VehicleStatus, g("status_topic"), self.on_status, qos)
            self.pending = None                               # 벤치: 마지막 명령의 기록(수락·무장 상태를 기다리는 중)
            self.ts = (None, None, None)                      # timesync (PX4 timestamp, estimated_offset, round_trip_time)
            if self.bench is not None:
                if VehicleCommandAck is None:
                    raise RuntimeError("bench_arm: px4_msgs 에 VehicleCommandAck·TimesyncStatus 가 없다")
                self.create_subscription(VehicleCommandAck, "/fmu/out/vehicle_command_ack", self.on_ack, qos)
                self.create_subscription(TimesyncStatus, "/fmu/out/timesync_status", self.on_timesync, qos)
            self.create_subscription(VehicleLandDetected, "/fmu/out/vehicle_land_detected", self.on_land, qos)
            self.cmd_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)
            self.mode_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
            self.sp_pub = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)
        self.csv = open(os.path.join(g("result_dir"), "event_log.csv"), "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv)
        self.writer.writerow(["wall_ts", "event", "sc_state", "ap_state", "t_end_ms", "confirmed_ms", "decision_wall_ts",
                              "command_sent_wall_ts", "e2e_ms", "passive", "no_px4"])
        if self.bench is not None:
            self.bcsv = open(os.path.join(g("result_dir"), "bench_log.csv"), "w", newline="", encoding="utf-8")
            self.bw = csv.writer(self.bcsv)
            self.bw.writerow(["event", "t_end_ms", "t_sample_rx", "t_decision", "t_sc_rx", "t_cmd", "ack_rx", "px4_ack_ts", "ack_result",
                              "status_rx", "px4_status_ts", "arming_state", "ts_px4_timestamp", "ts_estimated_offset_us", "ts_rtt_us"])
        self.create_timer(0.1, self.control_loop)

    def on_alert(self, msg):
        d = nc.loads(msg.data)
        if d.get("phase") != nc.PHASE_DECISION:
            return
        now = time.time()
        if self.bench is not None:                            # 벤치: 판정을 받은 자리에서 명령(타이머 없음)
            ev = self.bench.on_decision(d)
            if ev is not None:
                self.bench_send(ev, d, now)
            return
        for ev in self.core.on_decision(d, now):
            if ev != "STALE_DECISION_DROPPED":
                self.last_msg = d
            self.handle_event(ev, d)

    def bench_send(self, ev, d, t_sc_rx):
        self.flush_pending()
        t_cmd = None
        if ev == "DISARM_CMD" and getattr(self, "last_arming", None) == 1:   # PX4 가 이미 스스로 껐음(지상 자동 해제): 보드 모듈처럼 명령 없음
            self.bw.writerow(["DISARM_SKIP_ALREADY_DISARMED", d.get("t_end_ms"), d.get("t_sample_rx"), d.get("fsm_pub_ts"), t_sc_rx] + [None] * 10)
            self.bcsv.flush()
            return
        if not (self.no_px4 or self.core.passive):
            v = VehicleCommand()
            v.timestamp, v.command, v.param1 = self._now_us(), CMD_COMPONENT_ARM_DISARM, 1.0 if ev == "ARM_CMD" else 0.0
            v.target_system = v.target_component = v.source_system = v.source_component = 1
            v.from_external = True
            t_cmd = time.time()
            self.cmd_pub.publish(v)
        self.pending = {"event": ev, "t_end_ms": d.get("t_end_ms"), "t_sample_rx": d.get("t_sample_rx"), "t_decision": d.get("fsm_pub_ts"),
                        "t_sc_rx": t_sc_rx, "t_cmd": t_cmd, "ack_rx": None, "px4_ack_ts": None, "ack_result": None,
                        "status_rx": None, "px4_status_ts": None, "arming_state": None, "want": 2 if ev == "ARM_CMD" else 1,
                        "deadline": time.time() + 2.0}

    def on_ack(self, m):
        p = self.pending
        if p is not None and p["ack_rx"] is None and int(m.command) == CMD_COMPONENT_ARM_DISARM:
            p["ack_rx"], p["px4_ack_ts"], p["ack_result"] = time.time(), int(m.timestamp), int(m.result)
            self.maybe_done()

    def on_status(self, m):
        self.last_arming = int(m.arming_state)
        p = getattr(self, "pending", None)
        if p is not None and p["status_rx"] is None and int(m.arming_state) == p["want"]:   # 1 DISARMED, 2 ARMED
            p["status_rx"], p["px4_status_ts"], p["arming_state"] = time.time(), int(m.timestamp), int(m.arming_state)
            self.maybe_done()

    def on_timesync(self, m):
        self.ts = (int(m.timestamp), int(m.estimated_offset), int(m.round_trip_time))

    def maybe_done(self):
        p = self.pending
        if p is not None and p["ack_rx"] is not None and p["status_rx"] is not None:
            self.flush_pending()

    def flush_pending(self):
        p, self.pending = self.pending, None
        if p is None:
            return
        self.bw.writerow([p["event"], p["t_end_ms"], p["t_sample_rx"], p["t_decision"], p["t_sc_rx"], p["t_cmd"], p["ack_rx"], p["px4_ack_ts"],
                          p["ack_result"], p["status_rx"], p["px4_status_ts"], p["arming_state"], *self.ts])
        self.bcsv.flush()

    def on_land(self, msg):
        for ev in self.core.on_land_detected(bool(msg.landed), time.time()):
            self.handle_event(ev, self.last_msg)

    def control_loop(self):
        if self.bench is not None:                            # 벤치: OFFBOARD 설정값을 보내지 않는다. 2 s 안에 답이 없으면 빈 칸으로 적음
            p = getattr(self, "pending", None)
            if p is not None and time.time() > p["deadline"]:
                self.flush_pending()
            return
        if not self.no_px4:
            m = OffboardControlMode()
            m.timestamp, m.position = self._now_us(), True
            self.mode_pub.publish(m)
            sp = TrajectorySetpoint()
            sp.timestamp, sp.position, sp.yaw = self._now_us(), [0.0, 0.0, -HOVER_ALT_M], 0.0
            self.sp_pub.publish(sp)
        for ev in self.core.tick_control(time.time()):
            self.handle_event(ev, self.last_msg)

    def handle_event(self, ev, d):
        # 이름을 'handle' 로 하면 rclpy Node 의 handle 속성을 덮어 Node.__init__ 의 'with self.handle:' 에서 AttributeError: __enter__ 로 죽는다
        cmd = {"OFFBOARD_MODE_CMD": (CMD_DO_SET_MODE, 1.0, 6.0, 0.0), "ARM_CMD": (CMD_COMPONENT_ARM_DISARM, 1.0, 0.0, 0.0),
               "DISARM_CMD": (CMD_COMPONENT_ARM_DISARM, 0.0, 0.0, 0.0), "LAND_CMD": (CMD_NAV_LAND, 0.0, 0.0, float("nan"))}
        sent = ""
        if ev in cmd:
            c, p1, p2, p4 = cmd[ev]
            if not (self.no_px4 or self.core.passive):
                v = VehicleCommand()
                v.timestamp, v.command, v.param1, v.param2, v.param4 = self._now_us(), c, p1, p2, p4
                if ev == "LAND_CMD":
                    v.param5 = v.param6 = v.param7 = float("nan")     # NaN = 현재 위치·헤딩에서 착륙
                v.target_system = v.target_component = v.source_system = v.source_component = 1
                v.from_external = True
                self.cmd_pub.publish(v)
            sent = time.time()
        rx = d.get("t_sample_rx")
        self.writer.writerow([time.time(), ev if not (ev in cmd and self.core.passive) else f"PASSIVE_SUPPRESS_{ev}",
                              self.core.state, d.get("ap_state", ""), d.get("t_end_ms", ""), d.get("confirmed_ms", ""),
                              d.get("fsm_pub_ts", ""), sent, (sent - rx) * 1000.0 if sent and rx else "",
                              int(self.core.passive), int(self.no_px4)])
        self.csv.flush()

    def _now_us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)


def main():
    if rclpy is None:
        raise SystemExit("[SC] rclpy 없음: 노드는 Jetson 에서 실행한다(로직 시험은 ScFsmCore 를 import)")
    rclpy.init()
    node = ScOffboardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
