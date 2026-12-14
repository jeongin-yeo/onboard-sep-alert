"""Hardware numbers for Tables 4 and 5 and the text, read from results/hw_distribution.json (same source as Supplement Table S6).
본문 표 4·하이라이트·초록·4.2·4.3절의 하드웨어 값 = Supplement 표 S6 과 같은 기준(results/hw_distribution.json, code/7_paper/26_hw_distribution.py).
표·본문·Supplement 가 모두 여기서 글자를 가져간다. 26_hw_distribution.py 를 다시 돌리면 이 값이 따라 바뀌고,
† 는 core_v3 로 잰 실행이 하나도 없으면 사라진다.
Usage (from sem2/): python outputs/paper/manuscript/build/hardware_values.py   → 값을 화면에 찍어 확인
"""
import json
from pathlib import Path

ACTA = next(q for q in Path(__file__).resolve().parents if q.name == "sem2")
H = json.loads((ACTA / "results/hw_distribution.json").read_text(encoding="utf-8"))
ALG = ("rule", "tcn", "gated")
V3 = {a for a, v in H["jetson_e2e_runs"].items() if v["core_v3"]}          # 이전 코어로 잰 Jetson 처리 시간 → †


def num(v, n):
    t = f"{v:.{n}f}"
    return t.lstrip("-") if float(t) == 0 else t


def row(key, stat, nj, np_):
    """표 4 한 줄: Jetson 세 칸, Pixhawk 세 칸. 칸 = (글, † 여부) 또는 None"""
    out = []
    for plat, n in (("jetson", nj), ("pixhawk", np_)):
        q = H[plat].get(key, {})
        out.append([(num(q[a][stat], n), int(plat == "jetson" and key in ("tick", "tcn") and a in V3)) if a in q else None for a in ALG])
    return out


def val(plat, key, a, n, stat="mean"):
    return num(H[plat][key][a][stat], n)


# 대기 전력(평균 기준, 표 4 의 전력 증가와 같은 통계값): Pixhawk = 재생 앞뒤 10분 대기 구간 4개의 평균, Jetson = 대기 10분 구간들의 평균
_px = sorted({x for a in ALG for x in H["pixhawk"]["power"][a]["idle"]["mean"]})
assert len(_px) == 4, _px
PX_IDLE = (num(_px[0], 2), num(_px[-1], 2), num(_px[-1] - _px[0], 2))
_je = {num(sum(v) / len(v), 2) for v in (H["jetson"]["power"][a]["idle"]["mean"] for a in ALG)}
assert len(_je) == 1, _je                                                   # 세 알고리즘의 대기 평균이 소수 둘째 자리까지 같음
JE_IDLE = _je.pop()
ARM = H["alert_to_armed"]

# 표 5 의 Flight computer power 행과 본문의 부하 시험·전체 기간 시험 숫자
R = ACTA / "results"
_J = lambda p: json.loads((R / p).read_text(encoding="utf-8"))


def _load_power():
    """20-ms load test 의 비행 컴퓨터 전력(battery_status 평균, W): (AI 쪽 Without, With, 비행 컴퓨터 쪽 Without, With).
    AI 쪽 = px4_board_1203 의 J-i 구간 A1·C, 비행 컴퓨터 쪽 = px4_board_1209 의 e2 두 번의 A1·C 평균(표 5 의 다른 줄과 같은 구간)."""
    ji = {p["phase"]: p for p in _J("px4_board_1209/analysis/jetson_px4_op1208.json")["ji_phases"]}
    e2 = [{p["phase"]: p for p in _J(f"px4_board_1209/analysis/{f}.json")["phases"]} for f in ("e2_13_07_50", "e2_14_20_27")]
    ai = [ji[q]["px4_power_w_mean"] for q in ("A1", "C")]
    fc = [sum(d[q]["power_w_mean"] for d in e2) / len(e2) for q in ("A1", "C")]
    return [num(x, 2) for x in (*ai, *fc)]


FC_POWER = _load_power()
# 부하 시험(A1·C)에서 5 W 넘는 전력 표본의 비율(%, 짧은 전류 펄스): 비행 컴퓨터 쪽 네 값은 ulog(px4_board_1209 의 13_07_50·14_20_27)의 battery_status 에서 센 값을 그대로 적음, AI 쪽은 분석 파일
_pulse = [2.9, 2.0, 1.4, 2.3] + [100 * p["px4_power_frac_above_5w"] for p in _J("px4_board_1209/analysis/jetson_px4_op1208.json")["ji_phases"] if p["phase"] in ("A1", "C")]
FC_PULSE = (f"{min(_pulse):.0f}", f"{max(_pulse):.0f}")
# 전체 기간 시험의 재생 속도: Pixhawk = 271,680 tick 을 보드가 잰 시간(wall_s)으로 나눔, Jetson = 실행 설정
_u = _J("px4_board_1209/session_130847/steps.json")
PX_SPEED = {a: 271680 * 900 / _u[f"e6_mode{m}"]["board"]["wall_s"] for a, m in (("rule", 3), ("tcn", 4), ("gated", 2))}
PX_SPEED_TXT = (f"{round(min(PX_SPEED.values()), -3):,.0f}", f"{round(max(PX_SPEED.values()), -3):,.0f}")
JE_TICK_MAX = max(H["jetson"]["tick"][a]["max"] for a in ALG)
assert all("_x12000_" in v["run"] for v in H["jetson_e2e_runs"].values())
JE_GAP_MS = 900 / 12000 * 1000                                              # 12000배속의 tick 간격 75 ms
assert JE_TICK_MAX < JE_GAP_MS                                              # 가장 긴 tick 도 tick 간격보다 짧다(49.3 ms = 간격의 66 %)
JE_GAP_PCT = (f"{100 * min(H['jetson']['tick'][a]['mean'] for a in ALG) / JE_GAP_MS:.0f}",
              f"{100 * max(H['jetson']['tick'][a]['mean'] for a in ALG) / JE_GAP_MS:.0f}", f"{100 * JE_TICK_MAX / JE_GAP_MS:.0f}")

if __name__ == "__main__":
    print("Pixhawk idle", _px, PX_IDLE, "Jetson idle", JE_IDLE, "v3", V3)
    for k in ("tick", "tcn", "rss", "growth", "cpu", "power"):
        print(k, row(k, "mean", 2, 2))
