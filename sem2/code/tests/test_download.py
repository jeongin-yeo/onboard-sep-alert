"""Tests of the POES downloader (poes_download) with fake HTTP responses, no network needed.
code/0_data/01_download_poes.py 테스트(네트워크 없이 가짜 응답): 서버 크기와 비교한 재다운로드·건너뜀, 전송 중단 시
원래 이름에 파일 없음, 자료일이 끝나기 전에 받은 파일 표시와 동결 제외."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import importlib
from datetime import date, datetime, timezone

import pytest

dl = importlib.import_module("poes_download")
D = date(2026, 9, 30)
FNAME = "poes_m03_20260930_raw.nc"
LM_LATE = "Thu, 01 Oct 2026 01:35:27 GMT"
LM_EARLY = "Wed, 30 Sep 2026 08:35:14 GMT"


class Resp:
    def __init__(self, status=200, body=b"", lm=LM_LATE, length=None, fail_after=None):
        self.status_code, self.body, self.fail_after = status, body, fail_after
        self.headers = {"Content-Length": str(len(body) if length is None else length), "Last-Modified": lm,
                        "Content-Type": "application/x-netcdf"}

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self.body), 1000):
            if self.fail_after is not None and i >= self.fail_after:
                raise ConnectionError("연결 끊김")
            yield self.body[i:i + 1000]


class Session:
    def __init__(self, head, get=None):
        self._head, self._get, self.n_get = head, get or head, 0

    def head(self, url, **kw):
        return self._head

    def get(self, url, **kw):
        self.n_get += 1
        return self._get


def local(tmp_path, data=None):
    p = tmp_path / "2026" / FNAME
    if data is not None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return p


def test_size_differs_redownloads(tmp_path):
    p = local(tmp_path, b"x" * 5000)                                   # 예전에 받은 부분 파일
    body = b"y" * 9000
    s = Session(Resp(body=body))
    r = dl.download_one(s, "metop03", D, tmp_path, False, 0)
    assert r["status"] == "OK" and s.n_get == 1 and p.read_bytes() == body and r["server_size"] == 9000


def test_size_equal_skips(tmp_path):
    local(tmp_path, b"y" * 9000)
    s = Session(Resp(body=b"y" * 9000))
    r = dl.download_one(s, "metop03", D, tmp_path, False, 0)
    assert r["status"] == "SKIP" and s.n_get == 0


def test_interrupted_transfer_leaves_no_file(tmp_path):
    s = Session(Resp(body=b"z" * 9000), Resp(body=b"z" * 9000, fail_after=4000))
    r = dl.download_one(s, "metop03", D, tmp_path, False, 0)
    assert r["status"] == "FAIL" and not local(tmp_path).exists()
    assert not local(tmp_path).with_suffix(".nc.part").exists()


def test_short_body_not_renamed(tmp_path):
    """받은 크기가 Content-Length 와 다르면 원래 이름으로 바꾸지 않는다(기존 파일도 그대로)."""
    p = local(tmp_path, b"old" * 1000)
    s = Session(Resp(body=b"z" * 9000), Resp(body=b"z" * 6000, length=9000))
    r = dl.download_one(s, "metop03", D, tmp_path, False, 0)
    assert r["status"] == "FAIL" and p.read_bytes() == b"old" * 1000


def test_received_before_day_end_flagged(tmp_path):
    """자료일(2026-09-30) 안에 받은 파일은 아직 갱신 중일 수 있으므로 표시·동결 제외. 다음 날 00:00 이후에 받으면 표시하지 않는다."""
    early = lambda: datetime(2026, 9, 30, 10, 27, tzinfo=timezone.utc)
    late = lambda: datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    r = dl.download_one(Session(Resp(body=b"y" * 9000, lm=LM_EARLY)), "metop03", D, tmp_path, False, 0, now=early)
    assert r["status"] == "OK" and r["may_be_updating"] is True
    m = dl.merge_manifest(tmp_path / "_m.json", "metop03", {"x": 1}, [r])
    assert m["may_be_updating_dates"] == ["20260930"]
    r2 = dl.download_one(Session(Resp(body=b"z" * 9500, lm=LM_EARLY)), "metop03", D, tmp_path, False, 0, now=late)
    assert r2["status"] == "OK" and r2["may_be_updating"] is False             # 자정 전 자료 종료 파일(이른 LM)도 최종본


def test_earliest_receive_from_old_manifest():
    runs = [{"started_utc": None}, {"started_utc": "2026-09-30T10:10:13+00:00"}]
    ok = {"date": "20260930", "status": "OK", "run_index": 1}
    skip = {"date": "20190101", "status": "SKIP", "run_index": 1}
    assert dl.may_be_updating(dl.earliest_receive(ok, runs), D) is True
    assert dl.may_be_updating(dl.earliest_receive(skip, runs), date(2019, 1, 1)) is False
    assert dl.lm_before_day_end(LM_EARLY, D) is True and dl.lm_before_day_end(LM_LATE, D) is False


def test_check_only_does_not_download(tmp_path):
    local(tmp_path, b"x" * 5000)
    s = Session(Resp(body=b"y" * 9000))
    r = dl.download_one(s, "metop03", D, tmp_path, False, 0, check_only=True)
    assert r["status"] == "CHECK" and r["size_match"] is False and s.n_get == 0


def test_missing_on_server(tmp_path):
    r = dl.download_one(Session(Resp(status=404)), "metop03", D, tmp_path, False, 0)
    assert r["status"] == "MISS"


@pytest.mark.parametrize("received,expect", [(None, None), (datetime(2026, 10, 1, tzinfo=timezone.utc), False),
                                               (datetime(2026, 9, 30, 23, 59, 59, tzinfo=timezone.utc), True)])
def test_may_be_updating_boundary(received, expect):
    assert dl.may_be_updating(received, D) is expect
