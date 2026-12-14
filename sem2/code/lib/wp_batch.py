"""Per-tick processing time of the Jetson watchpoint (WP) node from log_ap.csv, sharing one sample-batch time among the ticks it closed.
WP 노드 처리 시간의 tick 배분. log_ap.csv 의 wp_eval_ms 는 표본 묶음 하나의 처리 시간이다.
묶음 하나가 tick 여러 개를 닫으면(자료 공백 뒤 첫 표본 등) 그 묶음 시간이 모든 tick 에 똑같이 적힌 기록이 있다.
그런 기록은 tick 마다 더하면 묶음 시간이 tick 수만큼 중복되므로, 묶음 시간을 그 묶음의 tick 수로 나눈 값을 tick 시간으로 쓴다.
  wp_batch_ticks 열이 있는 기록: wp_eval_ms 가 이미 나눈 값 → 그대로
  그 열이 없는 기록: 연속한 tick 의 wp_eval_ms 가 똑같이 적혀 있으면 같은 묶음(perf_counter 시간이 우연히 똑같을 일은 없다)
"""
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))


def wp_per_tick(rows):
    """rows: log_ap.csv 를 csv.DictReader 로 읽은 목록(시간 순). tick 마다의 WP 시간(ms) 목록."""
    if rows and "wp_batch_ticks" in rows[0] and rows[0]["wp_batch_ticks"] not in ("", None):
        return [float(r["wp_eval_ms"]) for r in rows]
    out, i, n = [], 0, len(rows)
    while i < n:
        j = i + 1
        while j < n and rows[j]["wp_eval_ms"] == rows[i]["wp_eval_ms"]:
            j += 1
        v = float(rows[i]["wp_eval_ms"]) / (j - i)
        out += [v] * (j - i)
        i = j
    return out
