"""Entry point for evaluating a trained TCN model: runs code/lib/eval_model.py with the same arguments.

02_eval_model 입구: 본체는 code/lib/eval_model.py(다른 코드가 함수로도 불러 쓰므로 lib 에 둠). 인자는 그대로 넘긴다."""
import runpy
import sys
from pathlib import Path

_LIB = Path(__file__).resolve().parents[1] / "lib"
sys.path.insert(0, str(_LIB))
sys.argv[0] = str(_LIB / "eval_model.py")
runpy.run_path(str(_LIB / "eval_model.py"), run_name="__main__")
