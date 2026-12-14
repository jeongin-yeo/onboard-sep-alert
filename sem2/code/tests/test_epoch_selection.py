# Tests of TCN epoch selection: the requested selection metric picks the best epoch and every epoch checkpoint is saved.
import sys as _sys  # _EW = 저장소 루트. 그 아래 code/lib 를 import 경로에 넣는다
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import json
import numpy as np
import pytest
import tcn


def test_epoch_selection_uses_requested_metric_and_saves_all_epochs(tmp_path):
    import torch
    torch.set_num_threads(1)
    rng=np.random.default_rng(2)
    x=rng.normal(size=(32,1,14)).astype(np.float32)
    y=np.tile([0,1],16)
    scores={1:.4,2:.9,3:.5}
    model,h=tcn.train(x,y,x,y,0,max_epochs=3,patience=0,batch=16,
                      selection_metric='alarm_f1',epoch_evaluator=lambda p,e:{'alarm_f1':scores[e]},
                      checkpoint_dir=tmp_path/'epochs')
    assert h['best_epoch']==2
    assert len(list((tmp_path/'epochs').glob('epoch*.pt')))==3
    loaded,_=tcn.load(tmp_path/'epochs/epoch002.pt')
    for k,v in model.state_dict().items():
        assert torch.equal(v,loaded.state_dict()[k])
    assert len(json.loads((tmp_path/'epochs/history.json').read_text()))==3


def test_new_selection_metric_cannot_silently_fall_back():
    with pytest.raises(ValueError):
        tcn.train(None,None,None,None,0,selection_metric='alarm_f1')
