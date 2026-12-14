"""Generate sep_tables.h (C initialisers of the operating-point tables) from the deployment bundles' watchpoint/actionpoint YAML tables.

배포 묶음(data/bundles/consecutive/<모드>, data/bundles/final/<모드>)의 watchpoint·actionpoint 표를 파이썬과 같은 해석
(onboard_detector.tables.from_tables)으로 읽어 C 초기값(sep_tables.h: SEP_CFG_RULE, SEP_CFG_CLASSIFIER, SEP_CFG_GATED,
SEP_CFG_RULE_WINDOW, SEP_CFG_CLASSIFIER_WINDOW)으로 쓴다. 탑재에서는 이 구조체가 TC 로 올리는 표에 해당한다.
Usage (from sem2/): python code/mcu/core/gen_tables.py
"""
import sys as _sys  # code/lib 를 찾게 한다. 경로는 저장소 뿌리(_EW) 기준
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
import poes_io  # noqa: E402
from onboard_detector import classifier as clm, tables as tbm  # noqa: E402

BUNDLE = (_EW / "sem2/data/bundles/consecutive")
BUNDLE_W = (_EW / "sem2/data/bundles/final")           # fraction-of-window 운용점, 통일 결측 규칙(gated 도 이 묶음)
MODES = [(BUNDLE, "always_on_rule", "SEP_CFG_RULE", "SEP_MODE_RULE"), (BUNDLE, "always_on_classifier", "SEP_CFG_CLASSIFIER", "SEP_MODE_CLASSIFIER"),
         (BUNDLE_W, "gated", "SEP_CFG_GATED", "SEP_MODE_GATED"),
         (BUNDLE_W, "always_on_rule", "SEP_CFG_RULE_WINDOW", "SEP_MODE_RULE"), (BUNDLE_W, "always_on_classifier", "SEP_CFG_CLASSIFIER_WINDOW", "SEP_MODE_CLASSIFIER")]


def c_double(v):
    return repr(float(v))


def one(bundle, mode, name, cmode):
    w = poes_io.load_tables(bundle / mode / "watchpoint_table.yaml", bundle / mode / f"actionpoint_table_{mode}.yaml")
    tb = tbm.from_tables(w["watchpoint"], w["actionpoint"], mode)
    chans = list(tb.channels)
    assert len(chans) == 1, chans
    ch = tb.channels[chans[0]]
    a = tb.ap
    use_clf = mode != "always_on_rule"
    win = json.loads((bundle / mode / "deploy.json").read_text())["window_len"] if use_clf else 40
    zf = chans.index(tb.zero_frame_channel) if tb.zero_frame_channel else -1
    ci = list(tb.classifier_inputs or chans)
    wp = list(tb.watchpoints or chans)
    space = "SEP_SPACE_LOG10" if ch.space == "log10" else "SEP_SPACE_LINEAR"
    # 다른 궤도 레시피·통일 결측 칸: 기본값이면 쓰지 않는다(구조체 뒤 칸은 0 초기화).
    # bg_min_fraction 0.75 = 코어의 0(3/4 정수 규칙)
    mf = 0.0 if ch.bg_min_fraction == 0.75 else ch.bg_min_fraction
    recipe = (f", {c_double(ch.offset_min)}, {c_double(mf)}, {ch.bg_carry_days}"
              if (ch.offset_min, mf, ch.bg_carry_days) != (0.0, 0.0, 0) else "")
    expire = f", {a.expire_missing}" if a.expire_missing else ""
    fmax = f", {tb.ai_freeze_max}" if getattr(tb, "ai_freeze_max", None) else ""
    return f"""/* {mode}: {bundle.name}/{mode} */
static const sep_config_t {name} = {{
    1, {{ {{ {c_double(ch.bg_window_days)}, {c_double(ch.k)}, {c_double(ch.floor)}, {ch.sample_ratio}, {space}{recipe} }} }},
    {{ {int(chans[0] in wp)} }}, {{ {int(chans[0] in ci)} }}, {zf},
    {tb.bin_ms}LL, {tb.nominal},
    {{ {cmode}, {a.gate_n}, {a.alert_m}, {a.release_n if a.release_n is not None else -1}, {a.release_m if a.release_m is not None else -1},
      {"SEP_OR" if a.combine == "OR" else "SEP_AND"}, {int(a.alert_by == "rule")}, {int(a.gate_close == "classifier")},
      {int(a.tau_start is not None)}, {c_double(a.tau_start or 0)}, {c_double(a.tau_end or 0)}, {c_double(tb.tau)},
      {int(a.persistence == 'window')}, {a.entry_window or 0}, {a.release_window or 0},
      {c_double(a.entry_fraction or 0)}, {c_double(a.release_fraction or 0)}, {c_double(a.observed_fraction)}{expire} }},
    {int(use_clf)}, {win}, {int(getattr(tb, "ai_freeze", None) == "gate_open")},
    {c_double(clm.Z_EPS_LOG)}, {c_double(clm.Z_EPS)}, {c_double(clm.Z_CLIP)}{fmax}
}};
"""


def main():
    body = "\n".join(one(*m) for m in MODES)
    out = HERE / "sep_tables.h"
    out.write_text("/* sep_tables.h -- gen_tables.py 가 만든 파일(손으로 고치지 말 것). 배포 묶음의 표를 파이썬 tables.from_tables 로 해석한 값. */\n"
                   "#ifndef SEP_TABLES_H\n#define SEP_TABLES_H\n#include \"sep_core.h\"\n\n" + body + "\n#endif\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
