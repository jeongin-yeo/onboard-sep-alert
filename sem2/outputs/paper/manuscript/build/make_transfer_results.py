"""Extract the Table 6 numbers from the transfer result files and write transfer_results.json (read by make_tables.py).
표 6 숫자를 전이 결과 파일에서 뽑는다(손라벨 두 열과 NOAA 레시피 열을 따로).
- 손라벨(2024 년을 뺀 시험 구간): Metop-C 그대로 · 2024 라벨로 선택 — sources.json 이 가리키는 ramp_ai · ramp_gated 결과
  (Rule 선택 = 표 2 와 같은 공통 격자 + D → ramp_rule 의 "Rule tuned (grid + D)")
- NOAA SPE list(자료 전체 기간): 묶음 레시피(공통 격자 + D, 약한 자료는 고를 때만 뺌) —
  other_detectors/code/1_eval/16_recipe_common_grid.py 의 summary.csv · recipe.json
Usage (from sem2/): python outputs/paper/manuscript/build/make_transfer_results.py [recipe folder]
       recipe folder = folder with summary.csv and recipe.json of a new 16_recipe_common_grid.py run (default: the stored run below).
       File paths are written relative to the repository root.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = next(q for q in Path(__file__).resolve().parents if (q / "CITATION.cff").is_file())
MULTI = ROOT / "other_detectors"
D = MULTI / "results" / "transfer_hand_1202"
RECIPE = MULTI / "results/uni_1031/recipe_grid_daa5d1f2/orbit_class/with_all_far/select_f1_0.5_ev_5"   # 묶음 레시피 결과 폴더
if len(sys.argv) > 1:
    RECIPE = Path(sys.argv[1]).resolve()
S = {"PROBA-1": "PROBA-1", "CRaTER": "CRaTER", "GPS": "GPS ns56 P2"}       # 표 이름 → 자료 이름
H = Path(__file__).parent
SRC = json.loads((D / "sources.json").read_text(encoding="utf-8"))
rel = lambda p: Path(p).resolve().relative_to(ROOT).as_posix()             # recorded paths: relative to the repository root


def folder(sensor, what):
    r = [x["folder"] for x in SRC["runs"] if x["sensor"] == sensor and x["what"] == what]
    assert len(r) == 1, (sensor, what, r)
    return D / r[0]


def get(sensor, what, model):
    f = folder(sensor, what) / f"ramp_metrics_{sensor}_{what.split('_')[1]}.csv"
    x = pd.read_csv(f)
    r = x[(x.model == model) & x.get("scoring", pd.Series(index=x.index, dtype=object)).isna()]
    assert len(r) in (1, 3), (f, model, len(r))                # Rule 1 줄, TCN·Rule-gated 시드 3 줄
    return dict(f1=float(r.f1.mean()), fp=float(r.fp.mean()), delay=float(r.delay_h.mean()), n_events=int(r.n_events.iloc[0]),
                n=len(r), train=str(r.train.iloc[0]), file=rel(f))


rows, events = {}, {}
summ = pd.read_csv(RECIPE / "summary.csv")
rj = json.loads((RECIPE / "recipe.json").read_text(encoding="utf-8"))
for s, name in S.items():
    rows[s] = {"rule": {"asis": get(s, "ramp_ai", "Rule as Metop-C"), "tuned": get(s, "ramp_rule", "Rule tuned (grid + D)")},   # Rule 선택은 공통 격자 + D(ramp_rule)
               "tcn": {"asis": get(s, "ramp_ai", "TCN as Metop-C"), "tuned": get(s, "ramp_ai", "TCN fine-tuned")},
               "gated": {"asis": get(s, "ramp_gated", "Gated as Metop-C"), "tuned": get(s, "ramp_gated", "Gated fine-tuned")}}
    r = summ[summ.set == name].iloc[0]
    rows[s]["rule"]["recipe"] = dict(f1=float(r.new_f1), tp=int(r.new_tp), fp=int(r.new_fp), fn=int(r.new_fn), n_events=int(r.n_events),
                                     cls=str(r.cls), in_select=bool(r.in_select), file=rel(RECIPE / "summary.csv"))
    events[s] = dict(test=rows[s]["rule"]["asis"]["n_events"], tune=int(rows[s]["rule"]["tuned"]["train"].split()[0]), noaa=int(r.n_events))
    hand = [(m, c) for m in rows[s] for c in ("asis", "tuned")]
    m, c = max(hand, key=lambda mc: rows[s][mc[0]][mc[1]]["f1"])
    rows[s][m][c]["best"] = True                                     # 손라벨 두 열 안에서 가장 높은 값
recipe = {c: {k: rj["new"][c][k] for k in ("k", "D", "T", "q", "Te", "qe", "mean_f1", "min_f1")} | {"n_sets": len(rj["new"][c]["sets"])}
          for c in rj["new"]}
n_sel = int(summ.in_select.sum())
(H / "transfer_results.json").write_text(json.dumps(dict(rows=rows, events=events, recipe=recipe, n_records=len(summ), n_select=n_sel,
                                                      recipe_dir=rel(RECIPE)), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
for s in S:
    print(s, {m: {c: round(v["f1"], 3) for c, v in rows[s][m].items()} for m in rows[s]}, events[s])
print({c: (v["mean_f1"].__round__(3), v["n_sets"]) for c, v in recipe.items()}, "records", len(summ), "select", n_sel)
