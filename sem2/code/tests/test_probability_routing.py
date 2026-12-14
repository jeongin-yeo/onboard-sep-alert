"""Tests that classifier wrappers with split thresholds keep fold routing and scheduled model switches."""
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
from types import SimpleNamespace
import numpy as np
import training


def test_schedule_routes_probabilities_and_legacy_boolean():
    wrapper = training.SwitchClassifierWrapper(
        [(10, lambda w: .2), (20, lambda w: .9)], ['omni_p6'], .7)
    wrapper.window = lambda: np.zeros((1, 14))
    assert wrapper.probability(SimpleNamespace(t_end_ms=9)) is None
    assert wrapper.probability(SimpleNamespace(t_end_ms=10)) == .2
    assert wrapper(SimpleNamespace(t_end_ms=10)) is False
    assert wrapper.probability(SimpleNamespace(t_end_ms=20)) == .9
    assert wrapper(SimpleNamespace(t_end_ms=20)) is True


def test_fold_routes_probabilities_and_legacy_boolean(monkeypatch):
    monkeypatch.setattr(training.tcn, 'TorchModel', lambda model: model)
    wrapper = training.RoutedClassifierWrapper(
        [lambda w: .2, lambda w: .9], lambda t: {10: 0, 20: 1}.get(t), ['omni_p6'], .7)
    wrapper.window = lambda: np.zeros((1, 14))
    assert wrapper.probability(SimpleNamespace(t_end_ms=9)) is None
    assert wrapper.probability(SimpleNamespace(t_end_ms=10)) == .2
    assert wrapper(SimpleNamespace(t_end_ms=10)) is False
    assert wrapper.probability(SimpleNamespace(t_end_ms=20)) == .9
    assert wrapper(SimpleNamespace(t_end_ms=20)) is True
