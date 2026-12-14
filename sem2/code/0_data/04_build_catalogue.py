"""Entry point that builds the NOAA SEP event catalogue by running code/lib/catalogue_build.py with the same arguments.

04_build_catalogue 입구: 본체는 code/lib/catalogue_build.py(다른 코드가 함수로도 불러 쓰므로 lib 에 둠). 인자는 그대로 넘긴다."""
import runpy
import sys
from pathlib import Path

_LIB = Path(__file__).resolve().parents[1] / "lib"
sys.path.insert(0, str(_LIB))
sys.argv[0] = str(_LIB / "catalogue_build.py")
runpy.run_path(str(_LIB / "catalogue_build.py"), run_name="__main__")
