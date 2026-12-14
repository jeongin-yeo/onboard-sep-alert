"""ROS 2 replay feeder: publishes recorded 2-s detector samples (or 15-min ticks from a file) on /l1a_samples at a chosen speed.

replay_feeder_node.py -- 리플레이 공급기: L1a parquet 원래 표본(2초)을 /l1a_samples 로 흘린다.

측정 대상(WP/AP/AI/SC)과 분리된 별도 프로세스다(실제 위성에서는 표본이 검출기 버스로 들어옴). 비용은 따로 기록해 참고로만 보고한다.
한 번에 한 위성(metop03)의 L1a 만 읽는다. 표본 순서와 값은 한 프로세스 리플레이(code/lib/replay.iter_l1a)와 같다.
속도: speed = 1 이면 원래 표본 간격 그대로(실시간), 크면 가속 재생.
batch: 메시지 하나에 담는 표본 수(실시간이면 1, 가속이면 bin 하나 = 450 등). 끝나면 {"end": true} 를 보낸다(WP 가 마지막 bin 확정).
끝나면 result_dir 에 FEEDER_DONE(보낸 시각)을 남긴다(자원 측정 실행기 run_resource_acta.sh 가 종료 시점을 안다).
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

import numpy as np

import _node_common as nc

try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
except ImportError:
    rclpy = None

    class Node:                            # type: ignore
        pass


def sample_batches(sat: str, channels: list, start_ms: int, end_ms: int, batch: int):
    """[(t_ms, ifc_flag, {채널: #/s}), ...] 묶음을 시간 순으로."""
    import replay
    buf = []
    for _, tt, vals, ifc in replay.iter_l1a(sat, channels, start_ms, end_ms):
        cols = [np.asarray(vals[c], dtype=np.float64).tolist() for c in channels]
        for i, (t, f) in enumerate(zip(tt.tolist(), ifc.astype(np.int64).tolist())):
            buf.append((t, f, {c: cols[j][i] for j, c in enumerate(channels)}))
            if len(buf) >= batch:
                yield buf
                buf = []
    if buf:
        yield buf


def tick_batches(path: str, start_ms: int, end_ms: int, batch: int):
    """tick 입력: [int64 t_end_ms, f64 x] 파일(보드 e1 의 ticks_in.bin, e5 의 CRaTER e5_ticks.bin 과 같은 형식)을 [start, end) 만 batch 개씩."""
    r = np.fromfile(path, dtype=[("t", "<i8"), ("x", "<f8")])
    if start_ms:
        r = r[r["t"] >= start_ms]
    if end_ms:
        r = r[r["t"] < end_ms]
    for i in range(0, len(r), batch):
        yield [(int(t), float(x)) for t, x in zip(r["t"][i:i + batch], r["x"][i:i + batch])]


class ReplayFeederNode(Node):
    def __init__(self):
        super().__init__("replay_feeder_node")
        for k, v in (("sat", "metop03"), ("channels", "omni_p6"), ("start", ""), ("end", ""), ("speed", 1.0),
                     ("batch", 1), ("result_dir", "."), ("ticks_file", "")):
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value
        ms = lambda s: int(np.datetime64(s, "ms").astype(np.int64))
        self.speed = float(g("speed"))
        self.result_dir = g("result_dir")
        self.ticks_file, self.channel = g("ticks_file"), g("channels").split(",")[0]
        if self.ticks_file:                                   # tick 입력: 묶음 하나 = tick batch 개, 처리 시각 규칙은 표본과 같음(마지막 tick 시각 기준)
            self.it = tick_batches(self.ticks_file, ms(g("start")) if g("start") else 0, ms(g("end")) if g("end") else 0, int(g("batch")))
        else:
            self.it = sample_batches(g("sat"), g("channels").split(","), ms(g("start")), ms(g("end")), int(g("batch")))
        self.pub = self.create_publisher(String, nc.TOPIC_SAMPLES, nc.QOS_DEPTH)
        self.csv = open(os.path.join(g("result_dir"), "feeder_log.csv"), "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv)
        self.writer.writerow(["wall_ts", "first_t_ms", "n_samples", "publish_ms"])
        self.t0_wall, self.t0_data = None, None
        self.timer = self.create_timer(0.0, self.step)

    def step(self):
        # WP 가 /l1a_samples 를 구독하기 전에 보내면 첫 표본이 사라져(9000배 재생에서 첫 tick 약 9개) 준비일 배경이
        # 달라지고 다음 날 TCN 점수가 최대 0.12 달라진다. 그래서 구독자가 잡히고 2 초 뒤부터 보낸다.
        if self.t0_wall is None:
            if self.pub.get_subscription_count() < 1:
                self.sub_seen = None
                return
            if getattr(self, "sub_seen", None) is None:
                self.sub_seen = time.time()
            if time.time() - self.sub_seen < 2.0:
                return
        try:
            b = next(self.it)
        except StopIteration:
            s = String()
            s.data = nc.dumps({"end": True, "pub_ts": time.time()})
            self.pub.publish(s)
            self.timer.cancel()
            self.csv.close()
            with open(os.path.join(self.result_dir, "FEEDER_DONE"), "w", encoding="utf-8") as f:
                f.write(str(time.time()) + chr(10))
            return
        if self.t0_wall is None:
            self.t0_wall, self.t0_data = time.time(), b[0][0]
        wait = self.t0_wall + (b[-1][0] - self.t0_data) / 1000.0 / self.speed - time.time()
        if wait > 0:
            time.sleep(wait)
        t0 = time.perf_counter()
        s = String()
        s.data = nc.dumps({"ticks": b, "channel": self.channel, "pub_ts": time.time()} if self.ticks_file else {"samples": b, "pub_ts": time.time()})
        self.pub.publish(s)
        self.writer.writerow([time.time(), b[0][0], len(b), (time.perf_counter() - t0) * 1000.0])


def main():
    if rclpy is None:
        raise SystemExit("[feeder] rclpy 없음: 노드는 Jetson 에서 실행한다(로직 시험은 sample_batches 를 import)")
    rclpy.init()
    node = ReplayFeederNode()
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
