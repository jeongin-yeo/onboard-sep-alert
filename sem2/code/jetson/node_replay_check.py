"""Replay recorded samples through the four node logic classes on an in-process message bus and compare alerts with the single-Detector replay.

node_replay_check.py -- Jetson 없이 노드 로직을 녹화 입력(L1a 원래 표본)으로 재생해 한 프로세스 리플레이와 경보 목록을 비교한다.

WP/AP/AI/SC 노드의 로직 클래스(WpCore, ApCore, AiCore, ScFsmCore)를 한 프로세스 안의 메시지 버스(Bus)로 잇는다. 메시지는 노드처럼
JSON 으로 직렬화한다. shuffle 이면 구독자마다 FIFO 는 지키고 구독자 사이 처리 순서를 무작위로 한다(ROS 2 에서 토픽 사이 도착
순서는 보장되지 않음). 비교 기준은 sem2 리플레이(Detector 하나, 같은 표·같은 모델, 같은 표본)의 alert episode 다.
TC 에 의한 table load 를 넣으면(tc_at) 두 경로 모두 그 시각 이상인 첫 표본을 넣기 직전에 새 표를 적용한다.
Jetson 에서의 실측 동일성(같은 구간, 결측·00:00 갱신·TC 포함)은 Jetson 실행 스크립트(run_*.sh)에서 따로 확인한다.

--bundle <폴더>: code/5_deploy 의 묶음(watchpoint_table.yaml, actionpoint_table_<mode>.yaml, deploy.pt)을 노드와 같은 파일로
  읽는다(--model 을 주지 않으면 묶음의 deploy.pt).
Usage (from sem2/):
  python code/jetson/node_replay_check.py --sat metop03 --start 2021-10-25 --end 2021-11-08 --source metop01 --mode gated --model random
  python code/jetson/node_replay_check.py --sat metop03 --start 2022-01-01 --end 2022-03-01 --bundle data/bundles/final/gated --mode gated
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import argparse
import json
import random
import sys
from collections import deque

import numpy as np

import _node_common as nc
from ai_tcn_node import AiCore
from ap_fsm_node import ApCore
from onboard_detector import table_load as tlm
from onboard_detector.actionpoint import ALERT, ALERT_CLEARED
from onboard_detector import classifier as clm
from onboard_detector.classifier import ClassifierWrapper
from onboard_detector.step import Detector
from sc_offboard_node import ScFsmCore
from wp_poes_node import WpCore


class Bus:
    """구독자별 큐. publish(토픽, dict) → 구독자 큐에 JSON 문자열. run() 이 큐가 빌 때까지 처리."""

    def __init__(self, shuffle: bool = False, seed: int = 0):
        self.subs: dict = {}               # 토픽 → [(이름, 처리 함수)]
        self.queues: dict = {}             # 이름 → deque[(토픽, 문자열)]
        self.rng = random.Random(seed) if shuffle else None

    def subscribe(self, topic, name, fn):
        self.subs.setdefault(topic, []).append((name, fn))
        self.queues.setdefault(name, deque())

    def publish(self, topic, msg: dict):
        s = nc.dumps(msg)
        for name, _ in self.subs.get(topic, []):
            self.queues[name].append((topic, s))

    def run(self):
        fns = {(t, n): f for t, lst in self.subs.items() for n, f in lst}
        while True:
            ready = [n for n, q in self.queues.items() if q]
            if not ready:
                return
            name = self.rng.choice(ready) if self.rng else ready[0]
            topic, s = self.queues[name].popleft()
            for t, m in fns[(topic, name)](nc.loads(s)):
                self.publish(t, m)


class Pipeline:
    """노드 로직 네 개를 버스로 이은 것. decisions = AP 의 tick 판정(시간 순)."""

    def __init__(self, tables, model=None, shuffle=False, seed=0, meta=None):
        self.wp, self.ap = WpCore(tables), ApCore(tables)
        self.ai = AiCore(model, tables.classifier_inputs, tables.tau, **wrap_kw(tables, meta))             if tables.ap.mode != "always_on_rule" else None
        self.sc = ScFsmCore(passive=True)
        self.decisions, self.verdicts = [], []
        self.bus = b = Bus(shuffle, seed)
        b.subscribe(nc.TOPIC_SAMPLES, "wp", self._wp)
        b.subscribe(nc.TOPIC_WP, "ap_wp", lambda m: [(nc.TOPIC_ALERT, x) for x in self.ap.on_wp(m)])
        b.subscribe(nc.TOPIC_VERDICT, "ap_v", lambda m: [(nc.TOPIC_ALERT, x) for x in self.ap.on_verdict(m)])
        b.subscribe(nc.TOPIC_ALERT, "sc", self._sc)
        if self.ai is not None:
            b.subscribe(nc.TOPIC_WP, "ai_wp", lambda m: self._ai(self.ai.on_wp(m)))
            b.subscribe(nc.TOPIC_ALERT, "ai_a", lambda m: self._ai(self.ai.on_alert(m)))

    def _wp(self, m):
        out = self.wp.flush() if m.get("end") else self.wp.on_samples([tuple(s) for s in m["samples"]])
        return [(nc.TOPIC_WP, x) for x in out]

    def _ai(self, out):
        self.verdicts += out
        return [(nc.TOPIC_VERDICT, x) for x in out]

    def _sc(self, m):
        if m["phase"] == nc.PHASE_DECISION:
            self.decisions.append(m)
            self.sc.on_decision(m, 0.0)
        return []

    def feed(self, samples: list, batch: int):
        for i in range(0, len(samples), batch):
            self.bus.publish(nc.TOPIC_SAMPLES, {"samples": samples[i:i + batch]})
            self.bus.run()

    def end(self):
        self.bus.publish(nc.TOPIC_SAMPLES, {"end": True})
        self.bus.run()

    def table_load(self, watchpoint, actionpoint, mode):
        return self.wp.table_load(watchpoint, actionpoint, mode)

    def episodes(self) -> list:
        """[(ALERT 진입 tick, 해제 tick 또는 None)]."""
        eps = []
        for d in self.decisions:
            if any(e.endswith("->" + ALERT) for e in d["events"]):
                eps.append([d["t_end_ms"], None])
            if ALERT_CLEARED in d["events"]:
                eps[-1][1] = d["t_end_ms"]
        return [tuple(e) for e in eps]


def wrap_kw(tables, meta=None) -> dict:
    """분류기 래퍼 선택지(입력 길이·log z·게이트 시점 고정)를 표와 모델 meta 에서(코어 classifier.from_tables 와 같은 값)."""
    w = clm.from_tables(None, tables, meta)
    return dict(window_len=w.window_len, space=w.space, floors=w.floors, freeze=w.freeze, freeze_max=w.freeze_max)


def replay_episodes(tables, samples, model=None, tc=None, meta=None) -> tuple[list, dict]:
    """한 프로세스 리플레이 경로(Detector 하나). tc = (적용 시각 ms, 새 Tables). 반환: (episode 목록, 분류기 확률)."""
    t = tables
    clf = ClassifierWrapper(model, t.classifier_inputs, t.tau, **wrap_kw(t, meta)) if t.ap.mode != "always_on_rule" else None
    det = Detector(dict(t.channels), t.ap, t.bin_ms, t.nominal, classifier=clf, watchpoints=t.watchpoints,
                   classifier_inputs=t.classifier_inputs, zero_frame_channel=t.zero_frame_channel)
    eps, loaded = [], tc is None

    def add(tick):
        if any(e.endswith("->" + ALERT) for e in tick.ap.events):
            eps.append([tick.t_end_ms, None])
        if ALERT_CLEARED in tick.ap.events:
            eps[-1][1] = tick.t_end_ms

    for t_ms, ifc, values in samples:
        if not loaded and t_ms >= tc[0]:
            tlm.load_detector(det, tc[1], t_ms)
            loaded = True
        for tick in det.push_sample(t_ms, values, ifc):
            add(tick)
    for tick in det.flush():
        add(tick)
    return [tuple(e) for e in eps], (clf.probs if clf is not None else {})


def node_episodes(tables, samples, model=None, batch=450, shuffle=False, seed=0, tc=None, meta=None):
    """노드 경로. tc = (적용 시각 ms, watchpoint dict, actionpoint dict, mode). 반환: (episode, Pipeline)."""
    p = Pipeline(tables, model, shuffle, seed, meta)
    if tc is None:
        p.feed(samples, batch)
    else:
        k = next((i for i, s in enumerate(samples) if s[0] >= tc[0]), len(samples))
        p.feed(samples[:k], batch)
        p.table_load(tc[1], tc[2], tc[3])
        p.feed(samples[k:], batch)
    p.end()
    return p.episodes(), p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sat", default="metop03")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--source", default="metop01", help="params/<소스>/ 표")
    ap.add_argument("--mode", default="always_on_rule", choices=["always_on_rule", "always_on_classifier", "gated"])
    ap.add_argument("--model", default=None, help="random(무작위 초기화 TCN, 동일성 확인용) 또는 체크포인트 경로(기본 random, 묶음이면 deploy.pt)")
    ap.add_argument("--bundle", default=None, help="code/5_deploy 의 묶음 폴더")
    ap.add_argument("--batch", type=int, default=450)
    ap.add_argument("--shuffle", action="store_true")
    args = ap.parse_args()
    from replay_feeder_node import sample_batches
    if args.bundle:
        from pathlib import Path
        d = Path(args.bundle)
        tables, sha = nc.read_tables(d / "watchpoint_table.yaml", d / f"actionpoint_table_{args.mode}.yaml", args.mode)
        args.model = args.model or str(d / "deploy.pt")
    else:
        d = (_EW / "sem2/data/params") / args.source
        tables, sha = nc.read_tables(d / "watchpoint_table.yaml", d / "actionpoint_table_always_on_rule.yaml", args.mode)
        args.model = args.model or "random"
    model = meta = None
    if args.mode != "always_on_rule":
        import tcn
        if args.model == "random":
            tcn.set_seed(0)
            m = tcn.TCNClassifier(input_size=len(tables.classifier_inputs))
        else:
            m, meta = tcn.load(args.model)
        model = tcn.TorchModel(m)
    ms = lambda s: int(np.datetime64(s, "ms").astype(np.int64))
    samples = [s for b in sample_batches(args.sat, list(tables.channels), ms(args.start), ms(args.end), 100_000) for s in b]
    ref, probs = replay_episodes(tables, samples, model, meta=meta)
    got, p = node_episodes(tables, samples, model, args.batch, args.shuffle, meta=meta)
    pv = {v["t_end_ms"]: v["p"] for v in p.verdicts if v["p"] is not None}
    same = ref == got and pv == {int(k): v for k, v in probs.items()}
    print(json.dumps({"sat": args.sat, "period": [args.start, args.end], "mode": args.mode, "bundle": args.bundle,
                      "model": args.model, "model_sha256": nc.sha256_text(args.model) if args.model != "random" else None,
                      "gate_n": tables.ap.gate_n, "alert_m": tables.ap.alert_m, "tau": tables.tau, "gate_close": tables.ap.gate_close,
                      "tables_sha256": sha,
                      "n_samples": len(samples), "n_ticks": len(p.decisions), "n_episodes_replay": len(ref),
                      "n_episodes_nodes": len(got), "same_alerts": same, "n_inferences_replay": len(probs),
                      "n_verdicts_nodes": len(p.verdicts),
                      "n_inferences_nodes": len(pv), "same_probabilities": pv == {int(k): v for k, v in probs.items()}, "core_sha256": nc.core_sha256()}, indent=1))
    if not same:
        sys.exit(1)


if __name__ == "__main__":
    main()
