# pytest configuration for the Jetson node tests: puts the node modules and code/lib on the import path.
import sys as _sys  # code/lib 를 import 경로에 넣는다. _EW = 저장소 루트(CITATION.cff 가 있는 폴더)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import sys
from pathlib import Path

# Jetson 노드 모듈(code/jetson)과 sem2 스크립트 모듈(replay, tcn)을 테스트에서 import 할 수 있게 한다. 코어는 editable 설치.
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str((_EW / "sem2")))
