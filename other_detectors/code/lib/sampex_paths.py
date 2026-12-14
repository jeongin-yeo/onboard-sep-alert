"""Shared folder paths for the SAMPEX scripts (data, results, catalogue) plus the import path set-up for the sem2 library.
SAMPEX 스크립트 공통 경로.
판정 코어·채점(onboard_detector, match, poes_io, operating)은 sem2/code/lib 의 것을 그대로 쓴다.
"""
import sys as _sys  # 저장소 루트(_EW)를 찾아 sem2/code/lib 와 other_detectors/code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "sem2/code/lib", _EW / "other_detectors/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
from pathlib import Path

SX = Path(__file__).resolve().parent               # other_detectors/code/lib
MULTI = (_EW / "other_detectors")                                  # other_detectors
ACTA = MULTI.parent / "sem2"                  # sem2 폴더(판정 코어·채점 코드는 그 아래 code/lib)
DATA = MULTI / "data" / "sampex"                   # raw/, pet_parquet/, pset_raw/ (저장소에 넣지 않는다)
RES = (_EW / "other_detectors/results/sampex")
CAT = (_EW / "other_detectors/data/sampex_catalogue")
DOCS = (_EW / "other_detectors/results/sampex/docs")
for _p in (str(SX), str(ACTA)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
