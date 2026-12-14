"""Entry point that runs code/lib/build_crater_15min.py as a script, passing the command-line arguments through unchanged.
본체는 code/lib/build_crater_15min.py(다른 코드가 함수로도 불러 쓰므로 lib 에 둠). 인자와 사용법은 그 파일의 설명을 본다.
"""
import runpy
import sys
from pathlib import Path

_LIB = Path(__file__).resolve().parents[1] / "lib"
sys.path.insert(0, str(_LIB))
sys.argv[0] = str(_LIB / "build_crater_15min.py")
runpy.run_path(str(_LIB / "build_crater_15min.py"), run_name="__main__")
