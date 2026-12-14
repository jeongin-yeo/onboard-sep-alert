"""Tests that the pipeline modules and numbered entry scripts import cleanly and expose main() (nothing is run).
번호가 붙은 스크립트가 모두 import 되는지(실행하지 않음). 코어가 바뀌었을 때 스크립트 쪽 import 깨짐을 잡는다."""
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import importlib
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
# 함수로도 불러 쓰는 단계는 code/lib 의 모듈, 실행만 하는 단계는 code/<단계>/ 의 번호 입구에 있다.
# lib 모듈은 import, 입구는 파일 경로로 불러(래퍼는 import 하면 실행되므로 빼고) main 이 있는지 본다.
LIB_FROM_NUMBERED = ["poes_download", "catalogue_build", "label_gui", "match_cli", "rule_sweep", "rule_select", "rule_finish",
                     "train_cv", "finetune", "rule_retune", "metopc_run"]
ENTRY_FROM_NUMBERED = ["0_data/02_freeze_files.py", "0_data/03_build_l1a_parquet.py"]


@pytest.mark.parametrize("name", LIB_FROM_NUMBERED)
def test_script_imports(name):
    mod = importlib.import_module(name)
    assert hasattr(mod, "main")


@pytest.mark.parametrize("rel", ENTRY_FROM_NUMBERED)
def test_entry_imports(rel):
    import importlib.util
    path = _EW / "sem2" / "code" / rel
    assert "runpy.run_path" not in path.read_text(encoding="utf-8")
    spec = importlib.util.spec_from_file_location("entry_" + Path(rel).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "main")
