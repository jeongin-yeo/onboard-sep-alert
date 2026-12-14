"""ROS 2 AI node: keeps the classifier input buffer every tick and runs TCN inference on gate requests (/wp_results, /sep_alert → /ai_verdict).

ai_tcn_node.py -- AI 노드: 분류기 입력 버퍼(매 tick)와 TCN 추론(게이트가 열린 tick 만).

코어 분류기 래퍼(onboard_detector.classifier.ClassifierWrapper)를 그대로 쓴다: /wp_results 마다 update(tick)(게이트와 무관, 결정),
/sep_alert 의 phase = "gate" 를 받은 tick 에만 추론해 /ai_verdict(확률, p ≥ τ 판정)를 보낸다. z·window·τ 비교는 코어에 있다.
버퍼를 그 tick 에 맞추기 위해 tick 을 차례로 처리한다: tick t 를 update 한 뒤, AP 가 t 에 대해 "decision" 을 보낼 때까지(그 사이
"gate" 가 오면 추론) 다음 tick 을 update 하지 않는다. 토픽 사이 도착 순서가 바뀌어도 결과가 리플레이와 같다.
모델: sem2 tcn.TCNClassifier 체크포인트(tcn.load), window 하나씩 추론(tcn.TorchModel, 결정적 추론). 정밀도는 float32 그대로
  (Jetson 에서 정밀도를 바꾸면 판정 동일성 확인에서 차이가 날 수 있다).
TC 에 의한 table load: /wp_results 의 "tc"(WP 노드가 적용한 새 표)를 그 tick 을 update 하기 직전에 적용한다. τ 만 바꾼다
  (table_load.load_classifier, 입력 버퍼 유지). 기록 tc_log_ai.jsonl.
재부팅 복구: state_path 가 있으면 00:00 배경 갱신 tick(WP 와 같은 tick)을 마친 뒤 입력 버퍼를 포함한 상태를 저장한다.
최종 운용점 선택지(코어 classifier.from_tables): log z(watchpoint background_space), 입력 길이(체크포인트 meta window_len),
  게이트 시점 배경 고정(actionpoint ai_background_freeze, gated 만). 고정 상태는 AP 의 decision 메시지(ap_state·gate_open)로 갱신한다.
측정: zbuf_update_ms(상시), alert_transport_ms(AP → AI), infer_ms(추론 1회), activation_total_ms.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import csv
import json
import os
import time
from collections import deque
from time import perf_counter

import _node_common as nc
from onboard_detector import table_load as tlm
from onboard_detector import classifier as clm
from onboard_detector import tables as tbm
from types import SimpleNamespace

from onboard_detector.classifier import ClassifierWrapper

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
except ImportError:
    rclpy = None

    class Node:                            # type: ignore
        pass


class TopicDropError(RuntimeError):
    """토픽 큐 넘침 등으로 메시지를 잃음: 그대로 두면 AP·AI 가 서로를 끝없이 기다리므로 바로 멈춘다."""


class AiCore:
    """AI 로직(rclpy 무관). model: (채널 수, window_len) 배열 → 확률."""

    def __init__(self, model, channels, tau: float, **wrap):
        self.clf = ClassifierWrapper(model=model, channels=list(channels), tau=tau, **wrap)
        self.wp: deque = deque()
        self.cur = None                    # update 한 마지막 tick(AP 의 decision 을 기다리는 중)
        self.ap_msgs: dict = {}            # t_end_ms → AP 메시지 목록
        self.timing: deque = deque(maxlen=64)   # [t_end_ms, zbuf_update_ms, infer_ms] 최근 tick
        self.tc_log: list = []
        self.snapshot_due = False          # 00:00 배경 갱신 tick 을 마침(노드가 저장)
        self.finished: list = []           # 마친 tick 의 [t_end_ms, zbuf_update_ms](노드가 zbuf_log.csv 로 옮김)

    def on_wp(self, msg: dict) -> list:
        self.wp.append((nc.msg_to_tick(msg), msg.get("tc")))
        return self._advance()

    def on_alert(self, msg: dict) -> list:
        t = int(msg["t_end_ms"])
        # AP 는 tick 순서대로 gate → decision 을 보낸다(한 토픽, 순서 유지): 기다리는 tick 의 decision 없이 뒤 tick 메시지가 오면 유실
        if (self.cur is not None and t > self.cur.t_end_ms
                and not any(m["phase"] == nc.PHASE_DECISION for m in self.ap_msgs.get(self.cur.t_end_ms, []))):
            raise TopicDropError(f"/sep_alert 유실: tick {self.cur.t_end_ms} 의 decision 을 기다리는데 {t} 의 {msg['phase']} 가 옴")
        self.ap_msgs.setdefault(t, []).append(msg)
        return self._advance()

    def _advance(self) -> list:
        out = []
        while True:
            if self.cur is None:
                if not self.wp:
                    break
                self.cur, tc = self.wp.popleft()
                stale = [t for t in self.ap_msgs if t < self.cur.t_end_ms]
                if stale:
                    raise TopicDropError(f"/wp_results 유실: AP 가 판정한 tick {min(stale)} 이 AI 입력에 없음(다음 입력 {self.cur.t_end_ms})")
                if tc is not None:
                    self.tc_log.append(self.table_load(tc, self.cur.t_end_ms))
                t0 = perf_counter()
                self.clf.update(self.cur)                       # 게이트와 무관하게 매 tick(결정)
                self.timing.append([self.cur.t_end_ms, (perf_counter() - t0) * 1000.0, None])
            done = False
            for m in self.ap_msgs.pop(self.cur.t_end_ms, []):
                if m["phase"] == nc.PHASE_GATE:
                    t0 = perf_counter()
                    pos = self.clf(self.cur)            # 확률은 메시지로 보내고 코어 기록(probs)에서 지운다: 안 지우면 상시 TCN 7.75년 E2E 에서 RSS +27 MB
                    self.timing[-1][2] = (perf_counter() - t0) * 1000.0
                    out.append({"t_end_ms": self.cur.t_end_ms, "positive": pos,
                                "p": self.clf.probs.pop(self.cur.t_end_ms, None), "ai_pub_ts": time.time(),
                                "fsm_pub_ts": m.get("fsm_pub_ts"), "t_sample_rx": m.get("t_sample_rx")})
                else:
                    if hasattr(self.clf, "observe"):                # 게이트 시점 배경 고정 상태(다음 tick 의 z)
                        self.clf.observe(self.cur, SimpleNamespace(state=m["ap_state"], gate_open=m["gate_open"]))
                    done = True
            if not done:
                break
            self.snapshot_due = self.snapshot_due or any(c.bg_updated for c in self.cur.channels.values())
            self.finished.append(self.timing[-1][:2])
            self.cur = None
        return out

    def table_load(self, tc: dict, t_end_ms: int) -> dict:
        tables = tbm.from_tables(tc["watchpoint"], tc["actionpoint"], tc["mode"])
        tlm.require_same_classifier(self.clf, tables)          # 고정 설정이 바뀌면 재시작 필요(조용히 무시하지 않음)
        log = tlm.load_classifier(self.clf, tables.tau, t_end_ms)
        log["applies_from"] = "이 tick"
        return log


class AiTcnNode(Node):
    def __init__(self):
        super().__init__("ai_tcn_node")
        for k, v in (("watchpoint_table", ""), ("actionpoint_table", ""), ("mode", "gated"), ("result_dir", "."),
                     ("checkpoint", ""), ("torch_threads", 1), ("state_path", "")):
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value
        import tcn
        import torch
        torch.set_num_threads(int(g("torch_threads")))
        tables, self.table_sha = nc.read_tables(g("watchpoint_table"), g("actionpoint_table"), g("mode"))
        t0 = perf_counter()
        model, meta = tcn.load(g("checkpoint"))
        load_ms = (perf_counter() - t0) * 1000.0
        if list(meta["channels"]) != list(tables.classifier_inputs):
            raise ValueError(f"체크포인트 채널 {meta['channels']} != 표 AI 입력 {tables.classifier_inputs}")
        self.state_path = g("state_path")
        restored = nc.restore_state(self.state_path) if self.state_path else None
        w = clm.from_tables(None, tables, meta)
        wrap = dict(window_len=w.window_len, space=w.space, floors=w.floors, freeze=w.freeze, freeze_max=w.freeze_max)
        self.core = restored if isinstance(restored, AiCore) else AiCore(tcn.TorchModel(model), meta["channels"], tables.tau, **wrap)
        self.pub = self.create_publisher(String, nc.TOPIC_VERDICT, nc.QOS_DEPTH)
        self.sub_wp = self.create_subscription(String, nc.TOPIC_WP, self.on_wp, nc.QOS_DEPTH)
        self.sub_a = self.create_subscription(String, nc.TOPIC_ALERT, self.on_alert, nc.QOS_DEPTH)
        rd = g("result_dir")
        with open(os.path.join(rd, "ai_startup.json"), "w", encoding="utf-8") as f:
            json.dump({"model_load_ms": load_ms, "checkpoint": g("checkpoint"),
                       "checkpoint_sha256": nc.sha256_text(g("checkpoint")), "meta": meta,
                       "torch_threads": torch.get_num_threads(), "tables_sha256": self.table_sha,
                       "core_sha256": nc.core_sha256()}, f, indent=1, default=str)
        self.csv = open(os.path.join(rd, "ai_log.csv"), "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv)
        self.writer.writerow(["t_end_ms", "alert_transport_ms", "infer_ms", "activation_total_ms", "p", "positive"])
        self.tc_log = open(os.path.join(rd, "tc_log_ai.jsonl"), "a", encoding="utf-8")
        self.zbuf = csv.writer(open(os.path.join(rd, "zbuf_log.csv"), "w", newline="", encoding="utf-8"))
        self.zbuf.writerow(["t_end_ms", "zbuf_update_ms"])
        self.get_logger().info(f"[AI] ready, channels={meta['channels']}, tau={tables.tau}")

    def emit(self, out, t_rx):
        for v in out:
            t0 = perf_counter()
            s = String()
            s.data = nc.dumps(v)
            self.pub.publish(s)
            infer = next((x[2] for x in reversed(self.core.timing) if x[0] == v["t_end_ms"]), None) or 0.0
            tr = (t_rx - v["fsm_pub_ts"]) * 1000.0 if v.get("fsm_pub_ts") else ""
            self.writer.writerow([v["t_end_ms"], tr, round(infer, 4), round(infer + (perf_counter() - t0) * 1000.0, 4),
                                  v["p"], v["positive"]])
        self.csv.flush()
        self.zbuf.writerows(self.core.finished)
        self.core.finished.clear()
        if self.core.snapshot_due and self.state_path:
            nc.save_state(self.core, self.state_path)
            self.core.snapshot_due = False
        while self.core.tc_log:
            self.tc_log.write(json.dumps({**self.core.tc_log.pop(0), "wall_ts": time.time()}, ensure_ascii=False,
                                         default=str) + "\n")
            self.tc_log.flush()

    def on_wp(self, msg):
        self.emit(self.core.on_wp(nc.loads(msg.data)), time.time())

    def on_alert(self, msg):
        self.emit(self.core.on_alert(nc.loads(msg.data)), time.time())


def main():
    if rclpy is None:
        raise SystemExit("[AI] rclpy 없음: 노드는 Jetson 에서 실행한다(로직 시험은 AiCore 를 import)")
    rclpy.init()
    node = AiTcnNode()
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
