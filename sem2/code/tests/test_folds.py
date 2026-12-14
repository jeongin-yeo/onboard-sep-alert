"""Tests of calendar blocks, cross-validation fold assignment and boundary exclusion (folds module).
달력 block·fold·경계 제외 테스트."""
from __future__ import annotations
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import numpy as np

import folds as fdm

BIN = 15 * 60 * 1000
DAY = fdm.DAY_MS
A = 1_356_998_400_000                          # 2013-01-01T00:00Z
B = A + 200 * DAY


def blocks(events=((30, 31), (30.5, 32), (100, 101), (160, 160.5))):
    """block 과 tick 단위 가짜 window(이벤트 tick 만 양성)로 StratifiedGroupKFold fold 를 정한다."""
    iv = [(A + int(a * DAY), A + int(b * DAY)) for a, b in events]
    b = fdm.calendar_blocks(iv, A, B, BIN)
    t = A + BIN * np.arange(1, (B - A) // BIN + 1)
    y = np.zeros(len(t), int)
    for a, e in iv:
        y[(t >= a) & (t <= e)] = 1
    return iv, fdm.assign_folds(b, fdm.block_of(t, b), y)


def test_blocks_cover_period_contiguously_and_merge_satellites():
    """두 위성이 본 겹치는 이벤트(30~31일, 30.5~32일)는 event block 하나. block 은 개발 구간을 빈틈없이 덮는다."""
    iv, b = blocks()
    assert b["start_ms"].iat[0] == A and b["end_ms"].iat[-1] == B
    assert (b["start_ms"].to_numpy()[1:] == b["end_ms"].to_numpy()[:-1]).all()
    ev = b[b["kind"] == "event"]
    assert len(ev) == 3 and ev["n_events"].tolist() == [1, 1, 1]
    first = ev.iloc[0]
    assert first["start_ms"] == A + 20 * DAY and first["end_ms"] == A + 42 * DAY        # ±10일
    t = A + BIN * np.arange(1, (B - A) // BIN + 1)
    assert (fdm.block_of(t, b) >= 0).all()


def test_quiet_blocks_about_quiet_block_days():
    _, b = blocks()
    q = b[b["kind"] == "quiet"]
    assert ((q["end_ms"] - q["start_ms"]) / DAY).between(fdm.QUIET_BLOCK_DAYS * 0.5, fdm.QUIET_BLOCK_DAYS * 1.5).all()


def test_assign_folds_uses_k_folds_per_block():
    _, b = blocks()
    assert sorted(b["fold"].unique()) == list(range(fdm.K)) and fdm.QUIET_BLOCK_DAYS == 21


def test_stratified_folds_spread_events():
    """event block 이 여럿이면 StratifiedGroupKFold 가 fold 마다 양성을 나눠 준다(한 fold 에 몰리지 않음)."""
    ev = [(10 + 22 * i, 10.5 + 22 * i) for i in range(8)]                  # ±10일 block 이 서로 닿지 않는 간격
    iv, b = blocks(ev)
    s = fdm.fold_summary(b, iv)
    assert (s["n_independent_events"] >= 1).all()
    old = fdm.assign_folds_groupkfold(b.drop(columns="fold"), BIN)
    assert sorted(old["fold"].unique()) == list(range(fdm.K))


def test_boundary_exclusion_no_shared_input_ticks():
    """경계 제외 뒤에는 학습 window(14 tick)와 검증 window 가 입력 tick 을 공유하지 않는다. 경계마다 14 tick 을 뺀다."""
    _, b = blocks()
    t = A + BIN * np.arange(1, (B - A) // BIN + 1)
    fold = b["fold"].to_numpy()[fdm.block_of(t, b)]
    for f in range(fdm.K):
        val = fold == f
        drop = fdm.boundary_excluded(t, b, f, 14, BIN)
        assert not (drop & val).any()
        tr, v = t[~val & ~drop], t[val]
        j = np.searchsorted(v, tr)
        near = np.minimum(np.abs(tr - v[np.clip(j, 0, len(v) - 1)]), np.abs(tr - v[np.clip(j - 1, 0, len(v) - 1)]))
        assert near.min() > 13 * BIN
        edges = sum(1 for i in range(len(b)) if b.at[i, "fold"] == f
                    for nb in (i - 1, i + 1) if 0 <= nb < len(b) and b.at[nb, "fold"] != f)
        assert drop.sum() == 14 * edges


def test_fold_summary_counts_independent_events():
    iv, b = blocks()
    s = fdm.fold_summary(b, iv)
    assert s["n_independent_events"].sum() == 3 and np.isclose(s["days"].sum(), 200)
