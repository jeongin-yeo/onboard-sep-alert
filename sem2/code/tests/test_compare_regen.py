"""Tests that compare_regen ignores provenance fields (JSON keys, CSV columns) when comparing regenerated outputs.
compare_regen 의 출처 기록 걸러내기(JSON 키, CSV 열)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import compare_regen as CR  # noqa: E402


def test_json_prov_keys_removed():
    a = {"f1": 0.9, "created_utc": "x", "sub": [{"seconds": 1.0, "n": 3}]}
    b = {"f1": 0.9, "created_utc": "y", "sub": [{"seconds": 2.0, "n": 3}]}
    assert CR.strip_prov(a) == CR.strip_prov(b)
    assert CR.strip_prov(a) != CR.strip_prov({**b, "f1": 0.8})


def test_csv_seconds_column_removed():
    a = ["op,f1,seconds", "rule,0.9,4.7", "tcn,0.94,198.8"]
    b = ["op,f1,seconds", "tcn,0.94,205.2", "rule,0.9,4.5"]
    ha, ra, pa = CR.csv_without_prov(a)
    hb, rb, _ = CR.csv_without_prov(b)
    assert pa == ["seconds"] and ha == hb and ra == rb
    _, rc, _ = CR.csv_without_prov(["op,f1,seconds", "rule,0.8,4.7", "tcn,0.94,198.8"])
    assert rc != ra
