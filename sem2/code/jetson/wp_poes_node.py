"""ROS 2 WP node: bins raw 2-s samples from /l1a_samples into 15-min ticks, runs background/threshold/rule logic and publishes /wp_results.

wp_poes_node.py -- WP 노드: L1a 원래 표본 → 15분 집계 → 결측 규칙 → 배경·임계·규칙 판정.

판정 코어(onboard_detector.step.Detector)를 그대로 쓴다. 표본은 리플레이 공급기(replay_feeder_node.py)가 /l1a_samples 로 보내고,
tick 이 확정될 때마다 /wp_results 에 코어 Tick 전체(채널별 값·m·s·임계·판정, 결측 초기화 신호, 판정 가능 여부)를 싣는다.
Detector 는 코어 구조상 tick 마다 자기 actionpoint 도 돌리지만 그 결과는 쓰지 않는다(판정은 AP 노드, ap_fsm_node.py).
TC 에 의한 table load: ROS 2 parameter watchpoint_table·actionpoint_table(파일 경로)이 바뀌면 새 표를 읽어
  WP 부분을 바꾸고(onboard_detector.table_load.load_watchpoints) 기록을 tc_log_wp.jsonl 에 남긴다. 적용 뒤 첫 tick 메시지의 "tc" 에
  새 표를 실어 AP·AI 노드가 같은 tick 부터 적용한다(_node_common 설명). W 를 늘린 채널은 버퍼가 새 W 의 3/4 를 채울 때까지 이전 W·k 로
  판정하고, 전환 완료(Detector.table_events)도 tc_log_wp.jsonl 에 남긴다.
재부팅 복구: state_path 가 있으면 시작할 때 저장본에서 복구하고, 매일 00:00 배경 갱신 tick 마다 저장한다.
  AP·AI 노드도 같은 tick(메시지의 bg_update)을 처리한 뒤 저장하므로 세 저장본이 같은 tick 의 상태다(저장 위치는 실행 인자).
측정: tick 처리 시간(resample·판정 포함, wp_eval_ms), 배경 갱신이 든 tick 표시, 수신 벽시계.

Usage (Jetson, from sem2/): python3 code/jetson/wp_poes_node.py --ros-args -p watchpoint_table:=<경로> -p actionpoint_table:=<경로> -p mode:=gated
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import json
import os
import time
from time import perf_counter

import _node_common as nc
from onboard_detector import table_load as tlm
from onboard_detector import tables as tbm
from onboard_detector.step import Detector

try:
    import rclpy
    from rclpy.node import Node
    from rcl_interfaces.msg import SetParametersResult
    from std_msgs.msg import String
except ImportError:                       # rclpy 없는 PC: 로직 시험용(노드 실행은 Jetson)
    rclpy = None

    class Node:                            # type: ignore
        pass


class WpCore:
    """WP 로직(rclpy 무관). on_samples → /wp_results 메시지 목록."""

    def __init__(self, tables):
        t = tables
        self.det = Detector(dict(t.channels), t.ap, t.bin_ms, t.nominal, watchpoints=t.watchpoints,
                            classifier_inputs=t.classifier_inputs, zero_frame_channel=t.zero_frame_channel)
        self.last_t = None
        self.pending_tc = None             # 적용했지만 아직 tick 메시지에 싣지 않은 TC 표

    def _msgs(self, ticks, t_rx, dt_ms) -> list:
        # 표본 묶음 하나가 tick 여러 개를 닫으면(자료 공백 뒤 첫 표본 등) 묶음 처리 시간을 tick 수로 나눠 싣는다.
        # 묶음 전체 시간을 모든 tick 에 실으면 tick 당 평균이 중복으로 커진다(E2E 에서 12.8 → 15.5 ms).
        out = []
        n = max(len(ticks), 1)
        for tick in ticks:
            self.last_t = tick.t_end_ms
            m = nc.tick_to_msg(tick, t_sample_rx=t_rx, wp_pub_ts=time.time(), wp_eval_ms=dt_ms / n, wp_batch_ms=dt_ms, wp_batch_ticks=len(ticks),
                               bg_update=any(c.bg_updated for c in tick.channels.values()))
            if self.pending_tc is not None:
                m["tc"], self.pending_tc = self.pending_tc, None
            out.append(m)
        return out

    def on_samples(self, samples: list) -> list:
        """samples: [(t_ms, ifc_flag, {채널: #/s}), ...] 시간 순."""
        t_rx, t0, ticks = time.time(), perf_counter(), []
        for t_ms, ifc, values in samples:
            ticks += self.det.push_sample(int(t_ms), values, int(ifc))
        return self._msgs(ticks, t_rx, (perf_counter() - t0) * 1000.0)

    def on_ticks(self, rows: list, channel: str) -> list:
        """tick 입력(보드 e1·QEMU tick 입력 시험과 같은 입력): [(t_end_ms, 15분 평균 #/s), ...] → 구간화 없이 판정."""
        t_rx, t0 = time.time(), perf_counter()
        ticks = [self.det.step_tick(int(t), {channel: float(x)}) for t, x in rows]
        return self._msgs(ticks, t_rx, (perf_counter() - t0) * 1000.0)

    def flush(self) -> list:
        return self._msgs(self.det.flush(), time.time(), 0.0)

    def table_load(self, watchpoint: dict, actionpoint: dict, mode: str) -> dict:
        """새 표를 WP 에 적용하고 다음 tick 메시지에 실을 TC 를 준비한다."""
        tables = tbm.from_tables(watchpoint, actionpoint, mode)
        log = tlm.load_watchpoints(self.det, tables, self.last_t if self.last_t is not None else -1)
        self.det.ap = tables.ap
        self.pending_tc = {"watchpoint": watchpoint, "actionpoint": actionpoint, "mode": mode}
        log["applies_from"] = "다음 tick(AP·AI 도 그 tick 부터)"
        return log


class WpPoesNode(Node):
    def __init__(self):
        super().__init__("wp_poes_node")
        for k, v in (("watchpoint_table", ""), ("actionpoint_table", ""), ("mode", "gated"), ("result_dir", "."),
                     ("state_path", "")):
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value
        self.result_dir, self.state_path = g("result_dir"), g("state_path")
        tables, self.table_sha = nc.read_tables(g("watchpoint_table"), g("actionpoint_table"), g("mode"))
        restored = nc.restore_state(self.state_path) if self.state_path else None
        self.core = restored if isinstance(restored, WpCore) else WpCore(tables)
        self.pub = self.create_publisher(String, nc.TOPIC_WP, nc.QOS_DEPTH)
        self.sub = self.create_subscription(String, nc.TOPIC_SAMPLES, self.on_samples, nc.QOS_DEPTH)
        self.add_on_set_parameters_callback(self.on_params)
        self.tc_log = open(os.path.join(self.result_dir, "tc_log_wp.jsonl"), "a", encoding="utf-8")
        with open(os.path.join(self.result_dir, "wp_startup.json"), "w", encoding="utf-8") as f:
            json.dump({"tables_sha256": self.table_sha, "core_sha256": nc.core_sha256(), "restored": restored is not None,
                       "mode": g("mode")}, f, indent=1)
        self.get_logger().info(f"[WP] ready, restored={restored is not None}, tables={self.table_sha}")

    def on_samples(self, msg):
        d = nc.loads(msg.data)
        if d.get("end"):
            out = self.core.flush()
        elif "ticks" in d:
            out = self.core.on_ticks(d["ticks"], d["channel"])
        else:
            out = self.core.on_samples([tuple(s) for s in d["samples"]])
        for m in out:
            m["feeder_pub_ts"] = d.get("pub_ts")
            s = String()
            s.data = nc.dumps(m)
            self.pub.publish(s)
            if m["bg_update"] and self.state_path:
                nc.save_state(self.core, self.state_path)
                # 이어 시작할 입력 위치(이 묶음의 마지막 표본·tick 시각). 공급기는 이 시각 다음부터 보낸다(실험 묶음 S)
                last = d["ticks"][-1][0] if "ticks" in d else d["samples"][-1][0] if "samples" in d else None
                with open(str(self.state_path) + ".resume.json", "w", encoding="utf-8") as f:
                    json.dump({"last_input_t_ms": last, "tick_t_end_ms": m["t_end_ms"], "wall_ts": time.time()}, f)
        while self.core.det.table_events:
            self.tc_log.write(json.dumps({**self.core.det.table_events.pop(0), "wall_ts": time.time()},
                                         ensure_ascii=False, default=str) + "\n")
            self.tc_log.flush()

    def on_params(self, params):
        names = {p.name: p.value for p in params}
        if {"watchpoint_table", "actionpoint_table"} & set(names):
            g = lambda k: names.get(k, self.get_parameter(k).value)
            w, a, sha = nc.read_table_files(g("watchpoint_table"), g("actionpoint_table"))
            log = self.core.table_load(w, a, self.get_parameter("mode").value)
            log.update(wall_ts=time.time(), tables_sha256={"before": self.table_sha, "after": sha})
            self.table_sha = sha
            self.tc_log.write(json.dumps(log, ensure_ascii=False, default=str) + "\n")
            self.tc_log.flush()
            self.get_logger().info(f"[WP] TC table load: {log['changes']}")
        return SetParametersResult(successful=True)


def main():
    if rclpy is None:
        raise SystemExit("[WP] rclpy 없음: 노드는 Jetson 에서 실행한다(로직 시험은 WpCore 를 import)")
    rclpy.init()
    node = WpPoesNode()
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
