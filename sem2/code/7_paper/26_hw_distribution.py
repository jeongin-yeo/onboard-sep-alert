"""Re-aggregates the raw hardware records of both platforms into full distributions (mean, median, p99, max) for Supplement S5 and main-text Table 4.

하드웨어 실측값의 전체 분포(평균·중앙값·p99·최대) — Supplement S5 표와 본문 표 4 의 통계량. (이 docstring 의 첫 줄은 출력 JSON 의 "_about" 에 그대로 들어간다.)
두 플랫폼을 같은 기준으로 원본 기록에서 다시 집계한다. 본문 표 4·본문 값도 이 기준이다(outputs/paper/manuscript/build/hardware_values.py 가 이 JSON 을 읽음).
아래 "다른 기준" 이라 적은 Pixhawk 값은 25_board_values.py 의 기준이며, 그 값은 JSON 의 main_table4_pixhawk 에 함께 남긴다.

처리 시간(시험 구간 전체 271,680 tick, 2초 표본 입력)
  Time per tick   표본 집계 + 판정 + (TCN). 자료 공백 뒤 한꺼번에 닫힌 tick 은 그 처리 시간을 똑같이 나눠 가짐(모든 tick 을 셈).
                  Jetson = 노드 시간 합(01_jetson_runtime.one 과 같음), Pixhawk = analysis.json timing.per_tick_shared
                  (다른 기준: timing.all = 공백 tick 8,887개를 뺀 262,793 tick)
  TCN inference   신경망 호출 한 번. Jetson = AI 노드의 호출(infer_ms, 점수가 나온 호출만), Pixhawk = 15분 값 입력 실행(e1)에서 TCN 이 돈 tick
                  (판정 포함, 판정만은 중앙값 4~5 us). 다른 기준: e6 의 TCN tick = 표본 450개 집계까지 든 값.
가속 재생(9개 사례 x 3회, 9,000배속) = 원시 표본 기준
  표본            27회의 재생 구간(입력이 들어가는 동안) 안에 기록된 표본을 그대로 모음. Jetson 1 Hz, Pixhawk CPU·힙 2 Hz, 전력 5 Hz
  CPU 증가        재생 표본 - 대기 평균(대기 흩어짐이 0.2 %p 안이라 상수로 뺌)
  전력 증가       재생 표본의 통계량 - 대기 구간의 같은 통계량. Pixhawk 전력에 대기·재생 모두 표본의 20~24 % 를 차지하는 짧은 전류 펄스(5 W 위)가 있어
                  중앙값에서 평균을 빼면 -0.4 W 가 나오므로, 두 플랫폼 모두 같은 통계량끼리 뺌
  대기            Jetson 같은 노드를 띄우고 입력이 없는 10분 4회, Pixhawk 앞뒤 10분 2회. 구간마다 구해 평균
  Resident memory Jetson 노드 RSS 합, 입력 전 표본. Memory growth = 재생 표본 - 그 실행의 입력 전 중앙값. Pixhawk = NuttX 힙(cpuload.ram_usage x 827,040 B)
  Pixhawk 는 측정 스크립트가 콘솔로 보낸 상태 조회(top·free) 앞뒤 6초 표본을 뺌 — 힙 최대(+6 kB)는 모두, CPU 최대는 대부분 그 순간이다(시각 대조로 확인)
  Pixhawk 재생 구간 = session.log 의 'opened svNNN' 시각부터 보드가 잰 wall_s 만큼('file done' 은 한 번 유실됨)
경보 → 무장(39건, Rule-gated TCN) 판정 시각 → vehicle_status 무장

--jetson-tag 로 Jetson 실행 묶음을 고른다(기본 core4; 예: op1208 → e2e_op1208 셋·resource_acta_op1208·jetson_px4_op1208/a).
Pixhawk 쪽은 results/px4_board_1209 와 비행 기록 14_56_01.ulg(저장소에 없음, --ulog 로 경로를 준다.
기본값은 results/px4_board_1209/sd/BC/log/2026-12-09/14_56_01.ulg, pyulog 필요)를 읽는다. .ulg 가 없으면 같은 폴더의 14_56_01_topics.npz
(code/mcu/px4_sep_core_bench/ulog_extract.py 가 그 기록에서 뽑은 battery_status·cpuload)를 읽는다. 입력이 하나라도 없으면 목록을 찍고 멈춘다.
Usage (from sem2/): python code/7_paper/26_hw_distribution.py [--jetson-tag core4] [--ulog FILE] → results/hw_distribution.json·.md
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ACTA = next(q for q in Path(__file__).resolve().parents if q.name == "sem2")
sys.path.insert(0, str(ACTA / "code/lib"))
import ulog_topics  # noqa: E402
R = ACTA / "results"
B = R / "px4_board_1209"
ALG = ("rule", "tcn", "gated")
SC = {"rule": "fsm", "tcn": "ai", "gated": "gated"}
BASE = {"rule": "idle_ros_rule", "tcn": "idle_ros", "gated": "idle_ros"}
MODE = {"rule": 3, "tcn": 4, "gated": 2}
HEAP_B = 827040                                             # NuttX Umem total (session_235425 'free')
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
CONSOLE_S = 6.0
STATS = {"mean": np.mean, "median": np.median, "p95": lambda v: np.percentile(v, 95), "p99": lambda v: np.percentile(v, 99), "max": np.max}


def stats(v):
    v = np.asarray(v, float)
    assert len(v) and np.isfinite(v).all()
    return {"n": int(len(v)), **{k: float(f(v)) for k, f in STATS.items()}}


def increase(replay, idles, same_stat=False):
    """재생 통계량 - 대기 평균(same_stat 이면 대기의 같은 통계량). 대기는 구간마다 구해 평균"""
    s, b = stats(replay), [stats(i) for i in idles]
    return {"n": s["n"], **{k: s[k] - float(np.mean([x[k if same_stat else "mean"] for x in b])) for k in STATS},
            "replay": s, "idle": {k: [round(x[k], 4) for x in b] for k in STATS}}


# ------------------------------------------------------------------ Jetson
def jetson_e2e(tag):
    out, src = {"tick": {}, "tcn": {}}, {}
    for a in ALG:
        g = sorted((R / f"e2e_{tag}").glob(f"2026*_e2e_{SC[a]}_full_*"))
        old = not g
        if old:                                              # 이 묶음에 없는 운용점(core4 의 상시 TCN)은 e2e_1119(코어 v3) 실행을 쓴다(본문 표 4 의 †)
            g = sorted((R / "e2e_1119").glob(f"2026*_e2e_{SC[a]}_full_*"))
        assert len(g) == 1, (tag, a, g)
        d = g[0]
        src[a] = {"run": str(d.relative_to(R)).replace("\\", "/"), "core_v3": old}
        ap = pd.read_csv(d / "log_ap.csv", usecols=["t_end_ms", "wp_eval_ms", "fsm_eval_ms", "wp_batch_ticks"])
        assert ap.wp_batch_ticks.notna().all() and len(ap) == 271680 and ap.t_end_ms.is_unique     # wp_eval_ms 는 이미 묶음 tick 수로 나눈 값
        v = (ap.wp_eval_ms + ap.fsm_eval_ms).set_axis(ap.t_end_ms)
        if a != "rule":
            z = pd.read_csv(d / "zbuf_log.csv")
            i = pd.read_csv(d / "ai_log.csv")
            v = v.add(z.groupby("t_end_ms").zbuf_update_ms.sum(), fill_value=0).add(i.groupby("t_end_ms").infer_ms.sum(), fill_value=0)
            assert len(v) == 271680
            out["tcn"][a] = stats(i[i.p.notna()].infer_ms)
        out["tick"][a] = stats(v)
    return out, src


def tegra(p):
    t, w = [], []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"(\d\d)-(\d\d)-(\d{4}) (\d\d:\d\d:\d\d) .*VDD_IN (\d+)mW", ln)
        if m:
            t.append(f"{m[3]}-{m[1]}-{m[2]}T{m[4]}+09:00")
            w.append(int(m[5]) / 1000)
    return pd.to_datetime(t).astype("int64").to_numpy() / {"ns": 1e9, "us": 1e6, "s": 1}[pd.to_datetime(t).unit], np.array(w)


def nodes(d):
    p = pd.read_csv(d / "proc_log.csv")
    g = p[p.name.isin(["wp", "ap", "ai"])].groupby("wall_ts")
    return pd.DataFrame({"cpu": g.cpu_pct.sum(min_count=1), "rss": g.rss_kb.sum() / 1024}).reset_index()


def jetson_replay(tag):
    root = R / f"resource_acta_{tag}"
    idle = {}
    for sc in set(BASE.values()):
        cpu, pw = [], []
        for d in sorted(root.glob(f"2026*_{sc}_x9000_rep*")):
            g = nodes(d)
            lo, hi = g.wall_ts.min() + 10, g.wall_ts.max()            # 노드를 띄운 직후 10초는 뺌(시작 전력 봉우리)
            t, w = tegra(d / "tegrastats.log")
            cpu.append(g[(g.wall_ts >= lo) & g.cpu.notna()].cpu.to_numpy())
            pw.append(w[(t >= lo) & (t <= hi)])
        assert len(cpu) == 4, (sc, len(cpu))
        idle[sc] = (cpu, pw)
    out = {k: {} for k in ("rss", "growth", "cpu", "power")}
    per_run = {}
    for a in ALG:
        D = sorted(root.glob(f"2026*_{SC[a]}_*_x9000_rep*"))
        assert len(D) == 27, (a, len(D))
        pre, grow, cpu, pw, rm = [], [], [], [], []
        for d in D:
            f = pd.read_csv(d / "feeder_log.csv", usecols=["wall_ts"]).wall_ts
            g, (t, w) = nodes(d), tegra(d / "tegrastats.log")
            p = g[g.wall_ts < f.min()].rss
            q = g[(g.wall_ts >= f.min() + 1) & (g.wall_ts <= f.max())]         # CPU 는 앞 1초의 평균이라 시작 1초 뒤부터
            assert len(p) >= 2 and q.cpu.notna().all()
            m = (t >= f.min()) & (t <= f.max())
            pre.append(p.to_numpy())
            grow.append((q.rss - p.median()).to_numpy())
            cpu.append(q.cpu.to_numpy())
            pw.append(w[m])
            rm.append((float(q.cpu.mean()), float(w[m].mean())))
        c = np.concatenate
        out["rss"][a], out["growth"][a] = stats(c(pre)), stats(c(grow))
        out["cpu"][a], out["power"][a] = increase(c(cpu), idle[BASE[a]][0]), increase(c(pw), idle[BASE[a]][1], same_stat=True)
        per_run[a] = {"cpu_pct_run_means": [min(x for x, _ in rm), max(x for x, _ in rm)], "power_w_run_means": [min(y for _, y in rm), max(y for _, y in rm)]}
    return out, per_run


# ------------------------------------------------------------------ Pixhawk
def pixhawk_time():
    e6, e1 = J(B / "session_130847/analysis.json"), J(B / "session_192125/analysis.json")
    ms = lambda t: {"n": t["n"], **{k: t[f"{k}_us"] / 1000 for k in ("mean", "median", "p99", "max")}}
    tick = {a: ms(e6[f"e6_mode{m}"]["timing"]["per_tick_shared"]) for a, m in MODE.items()}
    tcn = {a: ms(e1[f"e1_mode{MODE[a]}"]["timing"]["tcn"]) for a in ("tcn", "gated")}
    assert all(tick[a]["n"] == 271680 for a in ALG) and tcn["tcn"]["n"] == 243029 and tcn["gated"]["n"] == 18669
    judge = {a: e1[f"e1_mode{MODE[a]}"]["timing"]["no_tcn"]["median_us"] for a in ("tcn", "gated")}
    return {"tick": tick, "tcn": tcn}, judge


def pixhawk_replay(ulog):
    ses = B / "session_235425"
    log = (ses / "session.log").read_text(encoding="utf-8", errors="replace").splitlines()
    sec = lambda ln: float(re.match(r"\[\S+\s+([\d.]+)\]", ln).group(1))
    ph = J(B / "analysis/c_14_56_01.json")["phases"]
    off = next(sec(ln) for ln in log if "c idle before: idle" in ln) - ph[0]["t_start_s"]           # session.log 시각 → 비행 기록 시각(build/make_supplement_figures.py 의 pixhawk 과 같은 맞춤)
    cmd = [sec(ln) - off for ln in log if re.search(r"shell\| (top once|free)", ln)]
    opened = {}
    for ln in log:
        m = re.search(r"c \w+ mode \d rep \d: opened (sv\d+)", ln)
        if m:
            opened[int(m[1][2:])] = sec(ln) - off
    runs = J(ses / "steps.json")["c"]["runs"]
    assert len(runs) == 81 and all(r["pass"] for r in runs)
    win = {a: [(opened[r["sv"]], opened[r["sv"]] + r["board"]["wall_s"]) for r in runs if r["mode"] == m] for a, m in MODE.items()}
    start, dl = ulog_topics.load(ulog, ["battery_status", "cpuload"])                              # the .ulg, or the stored extract
    tm = lambda d: (d["timestamp"].astype("int64") - int(start)) / 1e6
    c, b = dl["cpuload"], dl["battery_status"]
    ok = (b["connected"] == 1) & (b["voltage_v"] > 1)
    tc, cpu, heap = tm(c), 100.0 * c["load"], c["ram_usage"] * HEAP_B / 1e6
    tb, pw = tm(b)[ok], (b["voltage_v"].astype(float) * b["current_a"])[ok]
    away = lambda t: ~np.any([np.abs(t - x) <= CONSOLE_S for x in cmd], axis=0)
    out = {k: {} for k in ("growth", "cpu", "power")}
    for i, a in zip((1, 3, 5), ALG):
        assert ph[i]["phase"] == f"svc-file-m{MODE[a]}" and ph[i - 1]["phase"] == ph[i + 1]["phase"] == "idle" and len(win[a]) == 27
        lo, hi = ph[i]["t_start_s"], ph[i]["t_start_s"] + ph[i]["duration_s"]
        assert all(lo - 1 <= x and y <= hi + 1 for x, y in win[a]), a                                # 27회 모두 그 운용점 구간 안
        inrun = lambda t, lag: np.any([(t >= x + lag) & (t <= y) for x, y in win[a]], axis=0) & away(t)
        idle = lambda t, v: [v[away(t) & (t >= p["t_start_s"]) & (t < p["t_start_s"] + p["duration_s"])] for p in (ph[i - 1], ph[i + 1])]
        out["cpu"][a] = increase(cpu[inrun(tc, 0.5)], idle(tc, cpu))                               # cpuload 는 앞 0.5초의 평균
        out["growth"][a] = increase(heap[inrun(tc, 0.0)], idle(tc, heap))
        out["power"][a] = increase(pw[inrun(tb, 0.0)], idle(tb, pw), same_stat=True)
        out["power"][a]["n_console_excluded"] = int(np.sum(np.any([(tb >= x) & (tb <= y) for x, y in win[a]], axis=0) & ~away(tb)))
        out["power"][a]["fraction_above_5w"] = {"replay": float(np.mean(pw[inrun(tb, 0.0)] > 5)), "idle": [float(np.mean(x > 5)) for x in idle(tb, pw)]}
    return out


def arm(tag):
    s = J(R / f"jetson_px4_{tag}" / "a" / "summary.json")
    je = [r["decision_to_status_us"] / 1000 for r in s["all"] if r["event"] == "ARM_CMD"]
    px = [e["vs_us"] / 1000 for r in J(B / "session_204407/steps.json")["a"]["runs"] for e in r["board"]["arm"] if e.get("event") == "armed" and e.get("vs_us", -1) >= 0]
    assert len(je) == len(px) == 39
    return {"jetson": {**stats(je), "min": min(je)}, "pixhawk": {**stats(px), "min": min(px)}}


ROWS = [("tick", "Time per tick (ms)", 2), ("tcn", "TCN inference (ms)", 2), ("rss", "Resident memory (MB)", 1), ("growth", "Memory growth (MB)", 2),
        ("cpu", "CPU load increase (% of a core)", 1), ("power", "Board power increase (W)", 2)]


def fmt(v, n):
    s = f"{v:,.{n}f}"
    return s.lstrip("-") if float(s.replace(",", "")) == 0 else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jetson-tag", default="core4")
    ap.add_argument("--ulog", default=str(B / "sd/BC/log/2026-12-09/14_56_01.ulg"))
    ap.add_argument("--arm-tag", default=None, help="경보 → 무장(jetson_px4_<tag>/a, L1)만 다른 실행에서 읽는다. 기본 = --jetson-tag")
    a = ap.parse_args()
    a.arm_tag = a.arm_tag or a.jetson_tag
    # stop before reading anything if an input is missing (the flight log and some raw records are not in the repository)
    need = [ulog_topics.source(a.ulog) or Path(a.ulog), R / f"e2e_{a.jetson_tag}", R / f"resource_acta_{a.jetson_tag}", R / f"jetson_px4_{a.arm_tag}" / "a" / "summary.json",
            B / "session_130847/analysis.json", B / "session_192125/analysis.json", B / "session_235425/session.log", B / "session_235425/steps.json",
            B / "session_204407/steps.json", B / "analysis/c_14_56_01.json", B / "paper_values.json"]
    miss = [str(p) for p in need if not Path(p).exists()]
    if miss:
        raise SystemExit("26_hw_distribution: missing inputs, nothing written:\n  " + "\n  ".join(miss))
    jt, src = jetson_e2e(a.jetson_tag)
    jr, per_run = jetson_replay(a.jetson_tag)
    pt, judge = pixhawk_time()
    pr = pixhawk_replay(a.ulog)
    if a.jetson_tag == "core4":                                  # 이미 쓰는 집계와 같은지
        rt = J(R / "runtime_core4.json")
        for k, q in (("rule", "rule_w"), ("tcn", "tcn_w"), ("gated", "gated")):
            assert abs(jt["tick"][k]["mean"] - rt[q]["runtime_mean"]) < 1e-6 and abs(jt["tick"][k]["p99"] - rt[q]["runtime_p99"]) < 1e-6, k
    main4 = J(B / "paper_values.json")["shown"]["t4"]
    doc = {"_about": __doc__.split("\n")[0], "jetson_tag": a.jetson_tag, "arm_tag": a.arm_tag, "jetson_e2e_runs": src, "jetson_per_run": per_run,
           "pixhawk_judgment_only_median_us": judge, "jetson": {**jt, **jr}, "pixhawk": {**pt, **pr}, "alert_to_armed": arm(a.arm_tag),
           "main_table4_pixhawk": main4}
    (R / "hw_distribution.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    L = ["| Quantity | Statistic | Jetson Rule | Jetson TCN | Jetson Rule-gated | Pixhawk Rule | Pixhawk TCN | Pixhawk Rule-gated |", "|---|---|" + "---:|" * 6]
    for key, lab, n in ROWS:
        for st in ("mean", "median", "p99", "max"):
            cells = [fmt(doc[p][key][k][st], n) if key in doc[p] and k in doc[p][key] else "–" for p in ("jetson", "pixhawk") for k in ALG]
            L.append(f"| {lab if st == 'mean' else ''} | {st} | " + " | ".join(cells) + " |")
    L += ["", "| Alert to armed state (ms), 39 alerts | min | median | mean | p95 | max |", "|---|" + "---:|" * 5]
    for p in ("jetson", "pixhawk"):
        L.append(f"| {p} | " + " | ".join(fmt(doc["alert_to_armed"][p][k], 2) for k in ("min", "median", "mean", "p95", "max")) + " |")
    md = "\n".join(L) + "\n"
    (R / "hw_distribution.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)
    for p in ("jetson", "pixhawk"):
        for q in ("cpu", "power", "growth"):
            for k in ALG:
                x = doc[p][q][k]
                if "idle" in x:
                    print(p, q, k, "n", x["n"], "replay", {s: round(x["replay"][s], 3) for s in STATS}, "idle", x["idle"], x.get("fraction_above_5w", ""))


if __name__ == "__main__":
    sys.exit(main())
