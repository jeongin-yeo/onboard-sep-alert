"""Aggregate the run folders written by run_resource_acta.sh into per-scenario latency, CPU, memory and power tables (CSV).

aggregate_resource_acta.py -- run_resource_acta.sh 결과 집계
(tegrastats 파서, 중앙값·p95(표본 30 미만이면 "n<30"), idle 대비 전력 차분).

입력: <results_root>/*/run_meta.json 이 있는 폴더(시나리오 idle·idle_ros·fsm·ai·gated, 반복).
집계 구간: 노드 로그는 tick 시각(t_end_ms)이 MEASURE_FROM 이후인 행만(앞은 배경 준비 구간). tegrastats 는 prestart 초를 뺀다.
출력(<results_root>/):
  resource_table.csv   (시나리오, 사례, 배속)마다 한 행
    - 지연 ms(중앙값·p95): wp_eval(집계·배경·규칙), dds_transport(WP→AP), fsm_eval, node_latency,
      alert_transport(AP→AI), infer(TCN 1회), activation_total, zbuf_update(AI 입력 버퍼, 매 tick)
    - 노드별 CPU %(평균)·RSS MB(평균·최대): proc_log.csv
    - 보드: 전력 mW·RAM MB·CPU %(평균), idle·idle_ros 대비 전력 차이
    - n_ticks, n_infer, AI 호출 비율, 모델 불러오기 ms
  resource_runs.csv    반복마다 같은 값(반복 사이 흩어짐 확인)
Usage (from sem2/): python3 code/jetson/aggregate_resource_acta.py <results_root>
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["idle", "idle_ros", "fsm", "ai", "gated", "e2e_fsm", "e2e_ai", "e2e_gated"]
MIN_P95 = 30
_RE_POWER = re.compile(r"VDD_IN (\d+)mW")
_RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_RE_CPU = re.compile(r"CPU \[([^\]]+)\]")
AP_COLS = ["wp_eval_ms", "dds_transport_ms", "fsm_eval_ms", "node_latency_ms"]
AI_COLS = ["alert_transport_ms", "infer_ms", "activation_total_ms"]


def ms_of(s: str) -> int:
    return int(np.datetime64(s, "ms").astype(np.int64))


def parse_tegrastats(rdir: Path, meta: dict) -> pd.DataFrame:
    path = rdir / "tegrastats.log"
    if not path.exists():
        return pd.DataFrame(columns=["power_mW", "ram_MB", "cpu_pct"])
    n_skip = int(np.ceil(meta.get("tegra_prestart_sec_excluded", 0) * 1000.0 / max(meta.get("tegra_interval_ms", 1000), 1)))
    rows = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p, r, c = _RE_POWER.search(line), _RE_RAM.search(line), _RE_CPU.search(line)
        vals = re.findall(r"(\d+)%", c.group(1)) if c else []
        rows.append({"power_mW": float(p.group(1)) if p else np.nan, "ram_MB": float(r.group(1)) if r else np.nan,
                     "cpu_pct": float(np.mean([float(v) for v in vals])) if vals else np.nan})
    d = pd.DataFrame(rows)
    return d.iloc[n_skip:].reset_index(drop=True)


def read_csv(rdir: Path, name: str, t_from: int | None) -> pd.DataFrame:
    p = rdir / name
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    d = pd.read_csv(p)
    if t_from is not None and "t_end_ms" in d:
        d = d[d.t_end_ms > t_from]
    return d


def stat(values) -> dict:
    a = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(a) == 0:
        return {"median": np.nan, "p95": np.nan, "n": 0}
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)) if len(a) >= MIN_P95 else "n<30", "n": len(a)}


def one_run(rdir: Path) -> dict:
    meta = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
    t_from = ms_of(meta["measure_from"]) if meta["scenario"] not in ("idle", "idle_ros") else None
    ap = read_csv(rdir, "log_ap.csv", t_from)
    ai = read_csv(rdir, "ai_log.csv", t_from)
    if "p" in ai:                         # 창에 결측이 있어 점수가 없는 요청(p 비어 있음)은 추론이 아니다
        ai = ai[ai.p.notna()]
    zb = read_csv(rdir, "zbuf_log.csv", t_from)
    pr = read_csv(rdir, "proc_log.csv", None)
    tg = parse_tegrastats(rdir, meta)
    out = {"scenario": meta["scenario"], "case": meta.get("case") or "", "rep": meta["rep"], "rdir": rdir.name, "speed": meta.get("speed"),
           "n_ticks": len(ap), "n_infer": int(ai.infer_ms.notna().sum()) if "infer_ms" in ai else 0}
    out["ai_call_frac"] = float(ap.gate_open.astype(str).str.lower().eq("true").mean()) if len(ap) and "gate_open" in ap else np.nan
    if meta["scenario"] == "ai":
        out["ai_call_frac"] = 1.0
    for df, cols in ((ap, AP_COLS), (ai, AI_COLS), (zb, ["zbuf_update_ms"])):
        for c in cols:
            s = stat(df[c]) if c in df else stat([])
            out[f"{c}_median"], out[f"{c}_p95"], out[f"{c}_n"] = s["median"], s["p95"], s["n"]
    if len(pr):
        pr = pr[pd.to_numeric(pr.cpu_pct, errors="coerce").notna()]
        for name, g in pr.groupby("name"):
            out[f"cpu_pct_{name}"] = float(pd.to_numeric(g.cpu_pct).mean())
            out[f"rss_MB_mean_{name}"] = float(g.rss_kb.mean() / 1024)
            out[f"rss_MB_max_{name}"] = float(g.hwm_kb.max() / 1024)
        node = pr[pr.name.isin(["wp", "ap", "ai", "sc"])]
        tot = node.assign(t=node.wall_ts.round(0)).groupby("t")[["cpu_pct", "rss_kb"]].sum()
        out["cpu_pct_nodes_sum"] = float(pd.to_numeric(tot.cpu_pct).mean()) if len(tot) else np.nan
        out["rss_MB_nodes_sum_max"] = float(tot.rss_kb.max() / 1024) if len(tot) else np.nan
    for c in ("power_mW", "ram_MB", "cpu_pct"):
        out[f"board_{c}_mean"] = float(tg[c].mean()) if len(tg) else np.nan
    st = rdir / "ai_startup.json"
    if st.exists():
        out["model_load_ms"] = json.loads(st.read_text(encoding="utf-8")).get("model_load_ms")
    return out


def run(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = [one_run(p.parent) for p in sorted(root.glob("*/run_meta.json"))]
    r = pd.DataFrame(runs)
    if r.empty:
        return r, r
    keys = ["scenario", "case", "speed"]                                     # 사례·배속마다 따로(사례 시나리오, 배속 대조)
    # groupby(dropna=False)·MultiIndex 정렬에 맡기지 않고 묶음마다 같은 행에서 이름과 값을 만든다
    # (Jetson 의 pandas 에서는 그렇게 하면 case 이름이 값과 한 칸씩 어긋나고 빈 case 가 사라진다)
    r["case"] = r["case"].fillna("").astype(str)
    r["speed"] = pd.to_numeric(r["speed"], errors="coerce")
    num = r.drop(columns=["rep", "rdir", "case", "scenario", "speed"]).apply(pd.to_numeric, errors="coerce")
    rows = []
    for (scn, case, speed), idx in r.groupby(["scenario", "case", "speed"], dropna=False, sort=False).groups.items():
        g = r.loc[idx]
        row = {"scenario": scn, "case": case, "speed": speed, **num.loc[idx].mean(numeric_only=True).to_dict(), "n_runs": len(g)}
        for c in [c for c in r.columns if c.endswith("_p95")]:             # 반복마다 p95 가 "n<30" 이면 표에도 그대로
            if any(isinstance(x, str) for x in g[c]):
                row[c] = "n<30"
        rows.append(row)
    t = pd.DataFrame(rows)
    t["_o"] = t.scenario.map({s: i for i, s in enumerate(ORDER)}).fillna(len(ORDER))
    t = t.sort_values(["_o", "case", "speed"]).drop(columns="_o").reset_index(drop=True)
    for base in ("idle", "idle_ros"):
        b = t.loc[t.scenario == base, "board_power_mW_mean"]
        if len(b):
            t[f"dP_vs_{base}_mW"] = t.board_power_mW_mean - float(b.mean())
    return t, r


def main(argv=None):
    argv = argv or sys.argv
    root = Path(argv[1])
    t, r = run(root)
    if t.empty:
        sys.exit(f"run_meta.json 이 있는 결과 폴더가 없다: {root}")
    t.to_csv(root / "resource_table.csv", index=False)
    r.to_csv(root / "resource_runs.csv", index=False)
    print(t.T.to_string())


if __name__ == "__main__":
    main()
