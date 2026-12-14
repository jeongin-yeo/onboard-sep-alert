"""Shared helpers of the Jetson ROS 2 nodes: table reading, tick <-> message conversion, topic names, state save/restore.

_node_common.py -- Jetson 노드 공통: 표 읽기, tick ↔ 메시지 변환, 토픽 이름, 상태 저장.

판정 수식은 여기에도 노드에도 없다. 판정은 sem2 의 코어(code/lib/onboard_detector, editable 설치, 개발 PC 와 같은 버전)를
그대로 import 해서 한다. 이 모듈은 rclpy 없이 import 된다(개발 PC 시험·bench 에서 노드 로직을 그대로 돌린다).
메시지는 std_msgs/String 의 JSON 이다. nan 은 JSON 확장 NaN 으로 그대로 보낸다(Python json 기본).
tick 메시지(/wp_results)는 코어 step.Tick 의 필드를 모두 담아 AP·AI 노드가 같은 Tick 을 다시 만든다(msg_to_tick).
TC 에 의한 table load 는 WP 노드가 받아(ROS 2 parameter) 적용하고, 적용 뒤 첫 tick 메시지의 "tc" 에 새 표를 실어 AP·AI 가
그 tick 을 처리하기 직전에 적용한다. 그래서 세 노드가 같은 tick 부터 새 표를 쓰고, 한 프로세스 리플레이와 경보 목록이 같다.
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import hashlib
import json
import pickle
import sys
from pathlib import Path

REPO = _EW
C_PD_ACTA = REPO / "sem2"
if str(C_PD_ACTA) not in sys.path:
    sys.path.insert(0, str(C_PD_ACTA))         # sem2 폴더. tcn(모델 정의)·replay(공급기)는 code/lib 에서, 코어는 editable 설치로 import

from onboard_detector import tables as tbm  # noqa: E402
from onboard_detector.step import ChannelTick, Tick  # noqa: E402

TOPIC_SAMPLES = "/l1a_samples"     # 리플레이 공급기 → WP, L1a 원래 표본
TOPIC_WP = "/wp_results"           # WP → AP·AI, tick 결과
TOPIC_ALERT = "/sep_alert"
TOPIC_VERDICT = "/ai_verdict"
PHASE_GATE, PHASE_DECISION = "gate", "decision"     # /sep_alert: 분류기 판정 요청(게이트 열림) / tick 판정
# 토픽 큐 깊이(KEEP_LAST). 긴 자료 공백 뒤 WP 가 빠진 tick 을 한꺼번에 발행하면(예: 2024-02-29, 9000배 재생) 깊이가 얕을 때
# tick 이 버려지고, AP·AI 가 서로 다른 tick 을 잃으면 AP 가 AI 판정을 끝없이 기다려 실행이 멈춘다. 가장 긴 공백인
# Metop03 2019-11-28 ~ 2020-01-01(34일 ≈ 3,260 tick)을 넘기도록 10000 tick(≈ 104일)으로 둔다. 판정 로직과는 무관하다.
# 유실은 AiCore 가 바로 오류로 알린다(멈춰서 기다리지 않음).
QOS_DEPTH = 10000


def sha256_text(path) -> str:
    """줄바꿈을 LF 로 맞춘 sha256(code/lib/poes_io.sha256_text 와 같은 값)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def core_sha256() -> dict:
    """코어 소스 파일별 sha256(poes_io.core_sha256 과 같은 값). 개발 PC 와 Jetson 의 코어가 같은지 manifest 로 비교한다."""
    import onboard_detector
    root = Path(onboard_detector.__file__).parent
    return {p.name: sha256_text(p) for p in sorted(root.glob("*.py"))}


def read_table_files(watchpoint_path, actionpoint_path) -> tuple[dict, dict, dict]:
    """YAML 표 두 개 → (watchpoint dict, actionpoint dict, {이름: sha256})."""
    import yaml
    w = yaml.safe_load(Path(watchpoint_path).read_text(encoding="utf-8"))
    a = yaml.safe_load(Path(actionpoint_path).read_text(encoding="utf-8"))
    return w, a, {"watchpoint": sha256_text(watchpoint_path), "actionpoint": sha256_text(actionpoint_path)}


def read_tables(watchpoint_path, actionpoint_path, mode: str):
    """→ (tables.Tables, {이름: sha256}). 리플레이와 같은 파일·같은 해석 함수(tables.from_tables)."""
    w, a, sha = read_table_files(watchpoint_path, actionpoint_path)
    return tbm.from_tables(w, a, mode), sha


def tick_to_msg(tick: Tick, **extra) -> dict:
    return {"t_end_ms": tick.t_end_ms, "confirmed_ms": tick.confirmed_ms, "zero_frame": tick.zero_frame,
            "watch": tick.watch, "gap_reset": tick.gap_reset, "gap_reset_classifier": tick.gap_reset_classifier,
            "inferable": tick.inferable, "missing_run": tick.missing_run,
            "channels": {ch: {"value": c.value, "observed": c.observed, "m": c.m, "s": c.s, "threshold": c.threshold,
                              "watch": c.watch, "bg_updated": c.bg_updated} for ch, c in tick.channels.items()},
            **extra}


def msg_to_tick(d: dict) -> Tick:
    chs = {ch: ChannelTick(c["value"], c["observed"], c["m"], c["s"], c["threshold"], c["watch"], c["bg_updated"])
           for ch, c in d["channels"].items()}
    return Tick(int(d["t_end_ms"]), chs, d["watch"], d["gap_reset"], d["inferable"], None, d["confirmed_ms"],
                d["zero_frame"], d["gap_reset_classifier"], int(d.get("missing_run", 0)))   # missing_run: 결측 만료 규칙용


def dumps(d: dict) -> str:
    return json.dumps(d)


def loads(s: str) -> dict:
    return json.loads(s)


def save_state(obj, path) -> str:
    """노드 상태 저장(재부팅 복구). 원자적 교체, 반환 sha256. 저장 시점은 00:00 배경 갱신 tick, 위치는 실행 인자."""
    raw = pickle.dumps(obj)
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(p)
    p.with_suffix(p.suffix + ".sha256").write_text(hashlib.sha256(raw).hexdigest(), encoding="utf-8")
    return hashlib.sha256(raw).hexdigest()


def restore_state(path):
    """저장본 → 객체. 없거나 해시가 다르면 None(콜드 스타트)."""
    p = Path(path)
    h = p.with_suffix(p.suffix + ".sha256")
    if not p.exists() or not h.exists():
        return None
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != h.read_text(encoding="utf-8").strip():
        return None
    return pickle.loads(raw)
