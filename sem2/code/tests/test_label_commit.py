"""Tests that hand labels are read from a git commit, not from the working tree, and that the commit and sha256 are recorded.
커밋된 손라벨만 읽는다: 지정 커밋의 파일을 읽고 작업 트리 수정본·새 파일은 쓰지 않으며, manifest 기록에
커밋 hash 와 파일 sha256 을 남긴다."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import hashlib
import subprocess

import pytest

import dataset as dsm
import poes_io

HEAD_ROW = "sat,channel,event_id,onset,peaks,end,note,unsure,labeled_at_utc,gui_git\n"
ROW1 = "metop01,omni_p6,1,2013-03-15T15:34:04.888Z,,2013-03-18T06:03:40.538Z,,False,2026-10-10T06:38:17.854Z,abc1234\n"
ROW2 = "metop01,omni_p6,2,2013-04-11T03:39:37.378Z,,2013-04-15T06:28:06.851Z,,False,2026-10-10T06:56:16.598Z,abc1234\n"


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    lab = tmp_path / "labels"
    lab.mkdir()
    (lab / "hand_labels_metop01_omni_p6.csv").write_bytes((HEAD_ROW + ROW1).encode())
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "labels")
    monkeypatch.setattr(poes_io, "REPO", tmp_path)
    return tmp_path, lab


def test_reads_committed_not_worktree(repo):
    _, lab = repo
    (lab / "hand_labels_metop01_omni_p6.csv").write_bytes((HEAD_ROW + ROW1 + ROW2).encode())     # 작업 중 수정
    (lab / "hand_labels_metop02_omni_p6.csv").write_bytes((HEAD_ROW + ROW1).encode())             # 커밋 안 된 새 파일
    df = dsm.load_hand_labels("metop01", label_dir=lab)
    assert list(df["event_id"]) == ["1"]
    assert dsm.load_hand_labels("metop02", label_dir=lab) is None
    assert len(dsm.load_hand_labels("metop01", label_dir=lab, commit=None)) == 2                 # 시험 자료용 경로만 작업 트리


def test_label_record_has_commit_and_sha(repo):
    root, lab = repo
    rec = dsm.label_record(["metop01", "metop02"], label_dir=lab)
    assert rec["commit"] == git(root, "rev-parse", "HEAD") and set(rec["files"]) == {"metop01"}
    f = rec["files"]["metop01"]
    assert f["sha256"] == hashlib.sha256((HEAD_ROW + ROW1).encode()).hexdigest() and f["worktree_differs"] is False
    (lab / "hand_labels_metop01_omni_p6.csv").write_bytes((HEAD_ROW + ROW1 + ROW2).encode())
    assert dsm.label_record(["metop01"], label_dir=lab)["files"]["metop01"]["worktree_differs"] is True


def test_older_commit_and_outside_path(repo, tmp_path_factory):
    root, lab = repo
    first = git(root, "rev-parse", "HEAD")
    (lab / "hand_labels_metop01_omni_p6.csv").write_bytes((HEAD_ROW + ROW1 + ROW2).encode())
    git(root, "commit", "-qam", "more")
    assert len(dsm.load_hand_labels("metop01", label_dir=lab)) == 2
    assert len(dsm.load_hand_labels("metop01", label_dir=lab, commit=first)) == 1
    with pytest.raises(ValueError):
        dsm.load_hand_labels("metop01", label_dir=tmp_path_factory.mktemp("outside"))
