"""Count instructions per processing stage (aggregation, background update, rule, TCN, state machine) of the C core under QEMU (Cortex-M7).

단계별 명령어 수(집계 / 배경 갱신 / Rule / TCN 을 따로). QEMU mps2-an500(Cortex-M7) -icount shift=0.
배포 판(base: double 배경, float32 TCN) 코어의 사본(build/prof/src)에 계수 지점(SEP_PROF)을 넣고 qemu_prof.c 로 돌린다. code/mcu/core 의 코어 파일은 바꾸지 않는다.
  tick 입력(ticks_in.bin)      Rule·TCN(always-on)·Gated: tick 마다 단계 1–7
  2초 표본 입력(samples_metop03.bin)  Rule: 단계 0(집계)의 합 — 집계는 세 방식이 같은 코드
계수 지점 한 쌍의 비용(빈 쌍)을 재서 단계 값에서 뺀다. 판정이 원본 실행과 같은지(check_core.compare)도 확인한다.
명령어 수는 사이클·시간이 아니다(파이프라인·캐시·메모리 대기 없음).
Usage (from sem2/): python code/mcu/light/prof_stages.py [analyze]   (analyze = QEMU 없이 저장된 출력으로 다시 집계)
Output: results/mcu/light/prof_stages.json
"""
import sys as _sys  # code/lib 를 찾게 한다. 경로는 저장소 뿌리(_EW) 기준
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import variants as V  # noqa: E402

cc = V.cc
NAMES = {0: "always_on_rule", 1: "always_on_classifier", 2: "gated", 3: "always_on_rule_window", 4: "always_on_classifier_window"}
STAGES = ["aggregate", "bg_update", "rule", "bg_push", "z_buffer", "ap_step", "tcn", "gate_freeze"]

MACROS = """
#ifdef SEP_PROF
extern volatile uint32_t g_prof[8];
#define PST() (*(volatile uint32_t *)0xE000E018)
#define PB(v) uint32_t v = PST()
#define PE(i, v) (g_prof[i] += ((v) - PST()) & 0xFFFFFFu)
#else
#define PB(v)
#define PE(i, v)
#endif
"""
PATCHES = [
    ("        int upd = bg_update_if_due(b, c->ch[ch].space, t_end_ms, &switched);",
     "        PB(_p1);\n        int upd = bg_update_if_due(b, c->ch[ch].space, t_end_ms, &switched);\n        PE(1, _p1);"),
    ("        sep_real thr = rule_threshold(b->m, b->s, c->ch[ch].k, c->ch[ch].floor, c->ch[ch].space, c->ch[ch].offset_min);\n        int wt = rule_watch(x, thr);",
     "        PB(_p2);\n        sep_real thr = rule_threshold(b->m, b->s, c->ch[ch].k, c->ch[ch].floor, c->ch[ch].space, c->ch[ch].offset_min);\n        int wt = rule_watch(x, thr);\n        PE(2, _p2);"),
    ("        rc |= bg_push(b, &c->ch[ch], t_end_ms, x);", "        PB(_p3);\n        rc |= bg_push(b, &c->ch[ch], t_end_ms, x);\n        PE(3, _p3);"),
    ("    tk->watch = (int8_t)(c->ap.mode == SEP_MODE_CLASSIFIER ? -1 : rule_combine(w, nw, c->ap.combine));",
     "    PB(_p2b);\n    tk->watch = (int8_t)(c->ap.mode == SEP_MODE_CLASSIFIER ? -1 : rule_combine(w, nw, c->ap.combine));\n    PE(2, _p2b);"),
    ("    if (c->use_classifier) clf_update(d, tk);", "    PB(_p4);\n    if (c->use_classifier) clf_update(d, tk);\n    PE(4, _p4);"),
    # sep_tick_ap: ap_step 뒤에 결측 만료 ap_expire 가 붙는다. 만료는 상태 기계 단계(5)에 넣고, clf_observe 는 단계 7
    ("    ap_step(d, tk);\n    ap_expire(d, tk);",
     "    PB(_p5);\n    ap_step(d, tk);\n    ap_expire(d, tk);\n    PE(5, _p5);"),
    ("    if (d->cfg.use_classifier) clf_observe(d, tk);",
     "    PB(_p7);\n    if (d->cfg.use_classifier) clf_observe(d, tk);\n    PE(7, _p7);"),
    ("    float p = sep_tcn_prob(z);", "    PB(_p6);\n    float p = sep_tcn_prob(z);\n    PE(6, _p6);"),
    ("        for (int ch = 0; ch < c->n_ch; ch++) mean[ch] = rs_make(&d->rs[ch], e, c->nominal, c->ch[ch].sample_ratio);",
     "        PB(_p0);\n        for (int ch = 0; ch < c->n_ch; ch++) mean[ch] = rs_make(&d->rs[ch], e, c->nominal, c->ch[ch].sample_ratio);\n        PE(0, _p0);"),
    ("        int rc = rs_push(&d->rs[ch], c->bin_ms, t_ms, values[ch], ifc_flag, &a, &b);",
     "        PB(_p0);\n        int rc = rs_push(&d->rs[ch], c->bin_ms, t_ms, values[ch], ifc_flag, &a, &b);\n        PE(0, _p0);"),
]


def make_prof_src():
    import shutil
    src, _ = V.make_src("base")                                      # 배포 판 사본(build/base/src)을 prof 로 복사해 고침
    dst = HERE / "build" / "prof" / "src"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    p = dst / "core" / "sep_core.c"
    c = p.read_text(encoding="utf-8")
    c = c.replace('#include "sep_core.h"', '#include "sep_core.h"\n' + MACROS, 1)
    for a, b in PATCHES:
        assert c.count(a) == 1, ("계수 지점 자리를 못 찾음", a[:60])
        c = c.replace(a, b)
    p.write_text(c, encoding="utf-8")
    return dst


def build(src, mode, kind, fin, fout, fcnt):
    out = HERE / "build" / "prof" / f"qemu_{kind}_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    elf = out / "prof.elf"
    defs = ["-DSEP_PROF", f"-DQC_MODE={mode}", f"-DQC_KIND={0 if kind == 'ticks' else 1}", f'-DQC_IN="{fin.as_posix()}"',
            f'-DQC_OUT="{fout.as_posix()}"', f'-DQC_CNT="{fcnt.as_posix()}"'] + (["-DSEP_NO_TCN"] if mode in (0, 3) else [])
    srcs = [HERE / "qemu_prof.c", V.TGT / "startup.c", src / "core" / "sep_core.c"] + ([] if mode in (0, 3) else [src / "core" / "sep_tcn.c"])
    V.subprocess.run([str(V.GCC), *V.M7, "-O2", *V.cflags("base"), *defs, f"-I{src / 'core'}", *map(str, srcs), "--specs=nano.specs",
                      "--specs=rdimon.specs", "-nostartfiles", "-Wl,--gc-sections", f"-T{V.TGT / 'mps2_an500.ld'}", f"-L{V.TGT}", "-lm",
                      "-o", str(elf)], check=True, cwd=out)
    return elf


def analyze_run(mode, kind, rc, kv, so, dt, fout, fcnt):
    run = {"exit": rc, "seconds": dt, "stdout": so}
    if rc == 0:
        ratio = 2_000_000 / kv["calib_counts"]
        pair = kv["pair_counts_x1000"] / 1000 * ratio                   # 계수 지점 한 쌍의 명령어 수
        run["insn_per_count"], run["pair_overhead_insn"] = ratio, pair
        ref = pd.read_parquet(cc.ref_path(NAMES[mode]))
        c = np.fromfile(fout, dtype=cc.TICK)
        rr = ref
        if kind == "samples":
            c = c[(c["t"] >= ref.t_end_ms.iloc[0]) & (c["t"] <= ref.t_end_ms.iloc[-1])]
            rr = ref.set_index("t_end_ms").reindex(c["t"]).rename_axis("t_end_ms").reset_index()
        cmp_ = cc.compare(c, rr)
        run["state_ticks_different"], run["alerts_identical"] = cmp_.get("state_ticks_different"), cmp_.get("alerts_identical")
        tot = {s: (kv[f"s{j}_hi"] << 32 | kv[f"s{j}_lo"]) * ratio for j, s in enumerate(STAGES)}
        run["total_insn"] = tot
        run["ticks"], run["records"], run["infer"] = kv["ticks"], kv["records"], kv["infer"]
        if kind == "samples":
            n_pair = kv["records"] + kv["ticks"]                     # rs_push 한 번(표본마다) + rs_make 한 번(tick 마다)
            run["aggregate_per_tick"] = (tot["aggregate"] - n_pair * pair) / kv["ticks"]
            run["aggregate_per_sample_push"] = None
        else:
            cnt = np.fromfile(fcnt, dtype="<u4").reshape(-1, 8).astype(float) * ratio
            t = c["t"]
            upd = (t % 86_400_000) == 900_000                        # log 배경 갱신 tick(00:15 에 끝나는 bin, background.py)
            ran = c["ran"].astype(bool)
            st = {}
            for j, s in enumerate(STAGES):
                v = cnt[:, j]
                if s == "aggregate":
                    continue
                sel = {"bg_update": upd, "tcn": ran}.get(s, np.ones(len(v), bool))
                w = np.clip(v[sel] - pair * (2 if s == "rule" else 1), 0, None)
                st[s] = {"mean": float(w.mean()) if len(w) else None, "median": float(np.median(w)) if len(w) else None,
                         "max": float(w.max()) if len(w) else None, "n": int(sel.sum())}
            apn = np.clip(cnt[:, 5] - cnt[:, 6] - pair * (1 + ran), 0, None)   # 상태기계에서 TCN 을 뺀 값
            st["ap_step_without_tcn"] = {"mean": float(apn.mean()), "median": float(np.median(apn)), "max": float(apn.max()), "n": int(len(apn))}
            st["bg_update_other_ticks"] = {"mean": float(np.clip(cnt[~upd, 1] - pair, 0, None).mean())}
            run["per_stage"] = st
            tot_tick = cnt.sum(axis=1)
            run["tick_total_max_at"] = {"is_bg_update_tick": bool(upd[np.argmax(tot_tick - cnt[:, 6])])}
    return run


def main():
    src = make_prof_src()
    work = HERE / "work"
    res = {"_about": __doc__.strip(), "stages": STAGES, "runs": {}}
    jobs = [(0, "samples"), (0, "ticks"), (2, "ticks"), (1, "ticks")]
    for mode, kind in jobs:
        fin = V.WORK / ("ticks_in.bin" if kind == "ticks" else "samples_metop03.bin")
        fout = work / f"prof_{kind}_{NAMES[mode]}.bin"
        fcnt = work / f"prof_{kind}_{NAMES[mode]}_cnt.bin"
        rc, kv, so, dt = V.qemu_run(build(src, mode, kind, fin, fout, fcnt))
        run = analyze_run(mode, kind, rc, kv, so, dt, fout, fcnt)
        res["runs"][f"{kind}_{NAMES[mode]}"] = run
        print(kind, NAMES[mode], {k: run.get(k) for k in ("exit", "seconds", "state_ticks_different", "alerts_identical", "pair_overhead_insn")}, flush=True)
        ((_EW / "sem2/results/mcu/light/prof_stages.json")).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def reanalyze():
    """QEMU 를 다시 돌리지 않고 저장된 stdout·출력 파일로 다시 집계(출력 파일을 다 쓰기 전에 읽은 경우 대비)."""
    res = json.loads(((_EW / "sem2/results/mcu/light/prof_stages.json")).read_text(encoding="utf-8"))
    work = HERE / "work"
    for key, run in list(res["runs"].items()):
        kind, name = key.split("_", 1)
        mode = {v: k for k, v in NAMES.items()}[name]
        kv = {k: int(v) for k, v in re.findall(r"(\w+) (\d+)", run["stdout"])}
        res["runs"][key] = analyze_run(mode, kind, run["exit"], kv, run["stdout"], run["seconds"],
                                       work / f"prof_{kind}_{name}.bin", work / f"prof_{kind}_{name}_cnt.bin")
        r = res["runs"][key]
        print(key, r.get("state_ticks_different"), r.get("alerts_identical"), flush=True)
    ((_EW / "sem2/results/mcu/light/prof_stages.json")).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


if __name__ == "__main__":
    reanalyze() if sys.argv[1:] == ["analyze"] else main()
