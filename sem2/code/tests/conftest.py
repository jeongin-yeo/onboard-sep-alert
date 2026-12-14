# pytest configuration: put the two code/lib folders and sem2/ on sys.path so the tests can import the project modules.
import sys as _sys  # _EW = 저장소 루트(CITATION.cff 가 있는 폴더). 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
from pathlib import Path

# sem2 의 스크립트 모듈(poes_io 등)을 테스트에서 import 할 수 있게 한다.
sys.path.insert(0, str((_EW / "sem2")))
