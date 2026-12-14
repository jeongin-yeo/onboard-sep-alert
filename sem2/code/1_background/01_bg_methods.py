"""Entry point for the comparison of background-estimation methods: runs code/lib/bg_methods.py with the same arguments.

01_bg_methods 입구: 본체는 code/lib/bg_methods.py(다른 코드가 함수로도 불러 쓰므로 lib 에 둠). 인자는 그대로 넘긴다."""
import runpy
import sys
from pathlib import Path

_LIB = Path(__file__).resolve().parents[1] / "lib"
sys.path.insert(0, str(_LIB))
sys.argv[0] = str(_LIB / "bg_methods.py")
runpy.run_path(str(_LIB / "bg_methods.py"), run_name="__main__")
