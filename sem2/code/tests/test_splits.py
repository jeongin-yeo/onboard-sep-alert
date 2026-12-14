"""Tests that the frozen split definitions and the catalogue they were built from are unchanged (sha256 check).
동결된 split 정의와 그때의 카탈로그가 바뀌지 않았는지 확인한다(data/splits/_splits_manifest.json 의 LF 기준 sha256)."""
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import hashlib
import json
from pathlib import Path


def sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


ROOT = (_EW / "sem2")
SPLITS = (_EW / "sem2/data/splits")


def test_frozen_files_unchanged():
    m = json.loads((SPLITS / "_splits_manifest.json").read_text(encoding="utf-8"))
    for name, rec in m["frozen"].items():
        assert sha256_text(SPLITS / name) == rec["sha256"], name
        assert sha256_text((_EW / "sem2/data/catalogue/noaa_sep_catalogue.csv")) == rec["catalogue_csv_sha256"], name


def test_test_b_abolished_development_is_continuous():
    """test B 는 쓰지 않는다: test 블록 없음, 개발 구간은 2013-01-01 ~ 2018-12-31 연속. 이전 동결본의 sha256 은 manifest 의 history 에 있다."""
    d = json.loads((SPLITS / "pretrain_test_period.json").read_text(encoding="utf-8"))
    assert d["status"] == "abolished" and d["blocks"] == []
    assert (d["development_period"]["start"], d["development_period"]["end"]) == (
        "2013-01-01T00:00:00Z", "2019-01-01T00:00:00Z")
    assert [(b["start"][:10], b["end"][:10]) for b in d["abolished_blocks"]] == [
        ("2013-07-05", "2014-02-09"), ("2017-11-01", "2018-06-08")]
    m = json.loads((SPLITS / "_splits_manifest.json").read_text(encoding="utf-8"))["frozen"]["pretrain_test_period.json"]
    assert m["history"][0]["sha256"] == d["abolished_version"]["sha256"] and m["reason"]
