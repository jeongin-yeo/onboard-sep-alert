"""ROS 2 AP node: runs the core alert state machine on each tick from /wp_results and publishes gate requests and decisions on /sep_alert.

ap_fsm_node.py -- AP 노드: persistence(N·M)·latch·해제(코어 actionpoint)로 tick 판정을 내고 /sep_alert 로 보낸다.

/wp_results 의 Tick 을 받아 코어 actionpoint 를 리플레이와 같은 호출(onboard_detector.step._ap_step)로 돌린다. 판정 수식은 없다.
분류기가 필요한 tick(게이트 열림·판정 가능): 같은 tick 의 AI 판정이 있어야 상태기계가 끝난다(현재 tick 판정으로만 명령).
  그래서 그 tick 은 상태를 되돌려 두고 /sep_alert 에 phase = "gate"(분류기 판정 요청)를 보낸 뒤, /ai_verdict 가 오면 같은 tick 을
  다시 돌린다. 기다리는 동안 뒤 tick 은 차례로 쌓아 둔다. 이렇게 하면 경보 목록이 리플레이(한 프로세스)와 같다.
  AI 판정 대기 상한(ai_timeout_s)은 정해 두지 않았다(기본 0 = 없음). 상한을 두면 넘긴 tick 은 분류기 출력 없음(None)으로 판정한다.
모든 tick 에 phase = "decision" 메시지를 보낸다(상태, 상태 변화, 게이트 열림, 분류기 실행 여부, 카운터, 판정 시각).
재부팅 복구: state_path 가 있으면 00:00 배경 갱신 tick(WP 와 같은 tick)의 판정 뒤에 상태를 저장한다.
TC 에 의한 table load: /wp_results 의 "tc"(WP 노드가 적용한 새 표)를 그 tick 을 처리하기 직전에 적용한다(actionpoint 설정과
  결합 채널을 즉시, 진입·해제 카운터 0·켜진 ALERT 유지, table_load.load_actionpoint). 기록 tc_log_ap.jsonl.
진입·해제 분리(τ_start/τ_end): AI 판정 메시지의 확률 p 를 코어에 그대로 넘긴다(VerdictClassifier.probability).
  p ≥ τ 판정만 넘기면 분리 설정 표를 읽을 때 멈춘다.
측정: wp_eval_ms(WP 처리, 메시지에서 옮김), dds_transport_ms(WP 발행 → AP 수신), fsm_eval_ms,
  node_latency_ms. log_ap.csv.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import copy
import csv
import json
import os
import time
from collections import deque
from time import perf_counter

import _node_common as nc
from onboard_detector import step as stm
from onboard_detector import table_load as tlm
from onboard_detector import tables as tbm
from onboard_detector.actionpoint import Actionpoint

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
except ImportError:
    rclpy = None

    class Node:                            # type: ignore
        pass


class NeedVerdict(Exception):
    """이 tick 의 AI 판정이 아직 없음."""


class VerdictClassifier:
    """AP 노드의 분류기: 같은 tick 의 AI 판정 메시지(positive, p)를 코어 _ap_step 에 넘긴다. 없으면 NeedVerdict."""

    def __init__(self, core):
        self.core = core

    def __call__(self, tick):
        return self.core._verdict(tick)["positive"]

    def probability(self, tick):
        return self.core._verdict(tick)["p"]


class ApCore:
    """AP 로직(rclpy 무관). on_wp / on_verdict → /sep_alert 메시지 목록."""

    def __init__(self, tables):
        self.ap = Actionpoint(tables.ap)
        self.watchpoints = list(tables.watchpoints)
        self.uses_classifier = tables.ap.mode != "always_on_rule"
        self.queue: deque = deque()
        self.verdicts: dict = {}           # t_end_ms → {"positive": True/False/None, "p": 확률/None}(None = 분류기 출력 없음)
        self.clf = VerdictClassifier(self)
        self.requested: set = set()
        self.tc_log: list = []             # 적용한 TC 기록(노드가 파일로 옮김)

    def _verdict(self, tick) -> dict:
        if tick.t_end_ms in self.verdicts:
            return self.verdicts[tick.t_end_ms]
        raise NeedVerdict

    def on_wp(self, msg: dict) -> list:
        self.queue.append((nc.msg_to_tick(msg), msg))
        return self._drain()

    def on_verdict(self, msg: dict) -> list:
        self.verdicts[int(msg["t_end_ms"])] = {"positive": msg["positive"], "p": msg.get("p")}
        return self._drain()

    def timeout(self, t_end_ms: int) -> list:
        """AI 판정 대기 상한을 넘긴 tick: 분류기 출력 없음으로 판정(상한 값은 정해 두지 않음)."""
        self.verdicts.setdefault(int(t_end_ms), {"positive": None, "p": None})
        return self._drain()

    def _drain(self) -> list:
        out = []
        while self.queue:
            tick, msg = self.queue[0]
            if "tc" in msg:
                self.tc_log.append(self.table_load(msg.pop("tc"), tick.t_end_ms))
            snap = copy.deepcopy(self.ap) if self.uses_classifier else None
            t0 = perf_counter()
            try:
                r = stm._ap_step(self.ap, tick, self.clf if self.uses_classifier else None, self.watchpoints)
            except NeedVerdict:
                self.ap = snap
                if tick.t_end_ms not in self.requested:
                    self.requested.add(tick.t_end_ms)
                    out.append({"phase": nc.PHASE_GATE, "t_end_ms": tick.t_end_ms, "fsm_pub_ts": time.time(),
                                "t_sample_rx": msg.get("t_sample_rx")})
                break
            self.queue.popleft()
            self.verdicts.pop(tick.t_end_ms, None)
            self.requested.discard(tick.t_end_ms)
            out.append({"phase": nc.PHASE_DECISION, "t_end_ms": tick.t_end_ms, "confirmed_ms": tick.confirmed_ms,
                        "ap_state": r.state, "events": r.events, "gate_open": r.gate_open,
                        "classifier_ran": r.classifier_ran, "classifier_positive": r.classifier_positive,
                        "n_rule": r.n_rule, "n_classifier": r.n_classifier, "n_release": r.n_release,
                        "watch": tick.watch, "inferable": tick.inferable, "fsm_eval_ms": (perf_counter() - t0) * 1000.0,
                        "fsm_pub_ts": time.time(), "t_sample_rx": msg.get("t_sample_rx"), "wp_pub_ts": msg.get("wp_pub_ts"),
                        "bg_update": bool(msg.get("bg_update")), "wp_eval_ms": msg.get("wp_eval_ms"),
                        "wp_batch_ms": msg.get("wp_batch_ms"), "wp_batch_ticks": msg.get("wp_batch_ticks")})
        return out

    def table_load(self, tc: dict, t_end_ms: int) -> dict:
        tables = tbm.from_tables(tc["watchpoint"], tc["actionpoint"], tc["mode"])
        log = tlm.load_actionpoint(self.ap, tables.ap, t_end_ms)
        if list(tables.watchpoints) != self.watchpoints:
            log["watchpoints"] = {"before": self.watchpoints, "after": list(tables.watchpoints)}
            self.watchpoints = list(tables.watchpoints)
        log["applies_from"] = "이 tick"
        return log


class ApFsmNode(Node):
    def __init__(self):
        super().__init__("ap_fsm_node")
        for k, v in (("watchpoint_table", ""), ("actionpoint_table", ""), ("mode", "gated"), ("result_dir", "."),
                     ("state_path", ""), ("ai_timeout_s", 0.0)):
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value
        tables, self.table_sha = nc.read_tables(g("watchpoint_table"), g("actionpoint_table"), g("mode"))
        restored = nc.restore_state(g("state_path")) if g("state_path") else None
        self.core = restored if isinstance(restored, ApCore) else ApCore(tables)
        self.state_path, self.ai_timeout_s = g("state_path"), float(g("ai_timeout_s"))   # 0 = 상한 없음(기본)
        self.pub = self.create_publisher(String, nc.TOPIC_ALERT, nc.QOS_DEPTH)
        self.sub_wp = self.create_subscription(String, nc.TOPIC_WP, self.on_wp, nc.QOS_DEPTH)
        self.sub_v = self.create_subscription(String, nc.TOPIC_VERDICT, self.on_verdict, nc.QOS_DEPTH)
        rd = g("result_dir")
        self.csv = open(os.path.join(rd, "log_ap.csv"), "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv)
        self.writer.writerow(["t_end_ms", "ap_state", "events", "gate_open", "classifier_ran", "wp_eval_ms", "bg_update",
                              "dds_transport_ms", "fsm_eval_ms", "node_latency_ms", "decision_wall_ts", "wp_batch_ms", "wp_batch_ticks"])
        self.tc_log = open(os.path.join(rd, "tc_log_ap.jsonl"), "a", encoding="utf-8")
        with open(os.path.join(rd, "ap_startup.json"), "w", encoding="utf-8") as f:
            json.dump({"tables_sha256": self.table_sha, "core_sha256": nc.core_sha256(), "restored": restored is not None,
                       "mode": g("mode"), "ai_timeout_s": self.ai_timeout_s}, f, indent=1)
        self.wait_since = None
        if self.ai_timeout_s > 0:
            self.create_timer(0.05, self.check_timeout)
        self.get_logger().info(f"[AP] ready, mode={g('mode')}, restored={restored is not None}")

    def publish(self, out, t_rx, t0):
        for m in out:
            s = String()
            s.data = nc.dumps(m)
            self.pub.publish(s)
            if m["phase"] == nc.PHASE_GATE:
                self.wait_since = time.time()
                continue
            self.wait_since = None
            dds = (t_rx - m["wp_pub_ts"]) * 1000.0 if m.get("wp_pub_ts") else ""
            self.writer.writerow([m["t_end_ms"], m["ap_state"], "|".join(m["events"]), m["gate_open"], m["classifier_ran"],
                                  m["wp_eval_ms"], m["bg_update"], dds, round(m["fsm_eval_ms"], 4), round((perf_counter() - t0) * 1000.0, 4), m["fsm_pub_ts"],
                                  m.get("wp_batch_ms", ""), m.get("wp_batch_ticks", "")])
            if self.state_path and m["bg_update"]:
                nc.save_state(self.core, self.state_path)
        self.csv.flush()
        while self.core.tc_log:
            self.tc_log.write(json.dumps({**self.core.tc_log.pop(0), "wall_ts": time.time()}, ensure_ascii=False,
                                         default=str) + "\n")
            self.tc_log.flush()

    def on_wp(self, msg):
        t_rx, t0 = time.time(), perf_counter()
        self.publish(self.core.on_wp(nc.loads(msg.data)), t_rx, t0)

    def on_verdict(self, msg):
        t_rx, t0 = time.time(), perf_counter()
        self.publish(self.core.on_verdict(nc.loads(msg.data)), t_rx, t0)

    def check_timeout(self):
        if self.wait_since is not None and time.time() - self.wait_since > self.ai_timeout_s and self.core.queue:
            self.get_logger().warn("[AP] AI 판정 대기 상한 초과: 분류기 출력 없음으로 판정")
            self.publish(self.core.timeout(self.core.queue[0][0].t_end_ms), time.time(), perf_counter())


def main():
    if rclpy is None:
        raise SystemExit("[AP] rclpy 없음: 노드는 Jetson 에서 실행한다(로직 시험은 ApCore 를 import)")
    rclpy.init()
    node = ApFsmNode()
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
