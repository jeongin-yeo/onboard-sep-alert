"""TCN classifier: model definition, training, fine-tuning, batch-1 inference and save/load (PyTorch).
tcn.py -- TCN 분류기 정의와 학습. torch 는 이 모듈에서만 import 한다(코어는 표준 라이브러리와 numpy).

구조: locuslab/TCN(MIT)의 Chomp1d·TemporalBlock·TemporalConvNet 에 분류 head(마지막 tick 은닉 상태 → 선형)를 붙였다.
  기본 채널 (16, 16, 16), kernel 3, dropout 0.2.
학습 설정(고정): Adam lr 1e-3, batch 256, class weight balanced(그 train 에서 계산), 최대 100 epoch,
  patience 15(val macro-F1), 가장 좋은 epoch 의 가중치로 되돌림.
  이진 nowcast 이므로 출력 2 클래스, 이벤트 확률 = softmax 의 1번.
파인튜닝: 소스 배포 모델에서 시작해 전 층을 lr 1e-4(학습 lr 의 1/10), batch·class weight 는 학습과
  같게, epoch = 소스 배포 모델의 epoch, 조기종료 없음. 사전학습 없는 대조군은 무작위 초기화·lr 1e-3·같은 epoch(train_epochs).
  양성 window 가 없으면 학습하지 않는다(파인튜닝 불가, NoPositiveError).
추론: window 하나씩(batch 1) 돌린다. 탑재체와 같은 경로이고, batch 크기에 따라 float32 결과가 1e-7 수준으로 달라지므로
  저장 확률과 실제 리플레이가 같아지게 한다(gated 선택의 조건: 결정적 추론).
sklearn 은 학습 함수 안에서만 import 한다(Jetson AI 노드는 모델 정의·불러오기·추론만 쓴다).
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 import 경로에 넣는다(_EW = 저장소 루트, 경로는 모두 _EW 기준)
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))

import json
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HIDDEN = (16, 16, 16)
KERNEL = 3
DROPOUT = 0.2
LR = 1e-3
BATCH = 256
MAX_EPOCHS = 100
PATIENCE = 15
N_CLASSES = 2
FINETUNE_LR = 1e-4     # 파인튜닝 학습률: 학습 lr(LR)의 1/10


class NoPositiveError(ValueError):
    """학습 자료에 양성 window 가 없다(파인튜닝 불가, 1차 모델 그대로)."""


class Chomp1d(nn.Module):
    """causal padding 으로 conv 출력 오른쪽에 남는 미래 쪽 padding 을 잘라낸다."""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


def _weight_norm(m):
    with warnings.catch_warnings():                 # 저장된 가중치와 같은 구조(weight_g·weight_v)를 위해 nn.utils.weight_norm 을 쓴다(FutureWarning 은 끔)
        warnings.simplefilter("ignore", FutureWarning)
        return nn.utils.weight_norm(m)


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=DROPOUT):
        super().__init__()
        self.conv1 = _weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding,
                                            dilation=dilation))
        self.chomp1, self.relu1, self.dropout1 = Chomp1d(padding), nn.ReLU(), nn.Dropout(dropout)
        self.conv2 = _weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding,
                                            dilation=dilation))
        self.chomp2, self.relu2, self.dropout2 = Chomp1d(padding), nn.ReLU(), nn.Dropout(dropout)
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        return self.relu(out + (x if self.downsample is None else self.downsample(x)))


class TCNClassifier(nn.Module):
    """입력 (batch, 채널 수, window_len) z [무차원] → 클래스 logit. 마지막(현재) tick 의 은닉 상태만 쓴다(causal)."""

    def __init__(self, input_size: int, hidden=None, kernel_size: int = KERNEL, dropout: float = DROPOUT,
                 n_classes: int = N_CLASSES):
        super().__init__()
        hidden = tuple(HIDDEN if hidden is None else hidden)       # 기본은 모듈 값(입력 길이 실험에서 층 수를 늘림)
        self.hidden = hidden
        layers = []
        for i, out_ch in enumerate(hidden):
            d = 2 ** i
            layers.append(TemporalBlock(input_size if i == 0 else hidden[i - 1], out_ch, kernel_size, 1, d,
                                        (kernel_size - 1) * d, dropout))
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden[-1], n_classes)

    def forward(self, x):
        return self.fc(self.tcn(x)[:, :, -1])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _epoch(model, opt, crit, Xtr, ytr, batch):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), batch):
        idx = perm[i:i + batch]
        opt.zero_grad()
        crit(model(Xtr[idx]), ytr[idx]).backward()
        opt.step()


def _setup(X, y, seed, model=None, lr=LR):
    if not np.asarray(y).any():
        raise NoPositiveError("양성 window 없음")
    set_seed(seed)
    from sklearn.utils.class_weight import compute_class_weight
    model = TCNClassifier(input_size=X.shape[1]) if model is None else model
    cw = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=np.asarray(y))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
    return model, torch.optim.Adam(model.parameters(), lr=lr), crit


def train(X_tr, y_tr, X_va, y_va, seed: int, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
          batch: int = BATCH, selection_metric: str = "macro_f1", epoch_evaluator=None,
          checkpoint_dir=None):
    """Train a fold, optionally select on a source-validation alarm metric.

    epoch_evaluator(p, epoch) returns named metrics; selection_metric is maximized.
    Checkpoint/history storage is opt-in and never overwrites deploy/fold files.
    The default reproduces the original macro-F1 early stopping exactly.
    """
    from sklearn.metrics import f1_score, precision_recall_fscore_support, average_precision_score
    if selection_metric != "macro_f1" and epoch_evaluator is None:
        raise ValueError("a non-default selection metric requires epoch_evaluator")
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if any(checkpoint_dir.glob("epoch*.pt")):
            raise FileExistsError(f"epoch checkpoint directory is not empty: {checkpoint_dir}")
    model, opt, crit = _setup(X_tr, y_tr, seed)
    Xtr, ytr = torch.as_tensor(X_tr, dtype=torch.float32), torch.as_tensor(np.asarray(y_tr), dtype=torch.long)
    Xva = torch.as_tensor(X_va, dtype=torch.float32)
    best, best_state, best_epoch, since, f1s = -float("inf"), None, 0, 0, []
    records = []
    for epoch in range(1, max_epochs + 1):
        _epoch(model, opt, crit, Xtr, ytr, batch)
        model.eval()
        with torch.inference_mode():
            logits = model(Xva)
            pred = logits.argmax(dim=1).numpy()
            prob = torch.softmax(logits, dim=1)[:, 1].numpy()
        f1 = f1_score(np.asarray(y_va), pred, average="macro", zero_division=0)
        f1s.append(float(f1))
        record = {"epoch": epoch, "macro_f1": float(f1)}
        if checkpoint_dir is not None or epoch_evaluator is not None:
            precision, recall, class_f1, _ = precision_recall_fscore_support(
                np.asarray(y_va), pred, labels=[0, 1], zero_division=0)
            record.update({"event_precision": float(precision[1]), "event_recall": float(recall[1]),
                           "event_f1": float(class_f1[1]), "quiet_f1": float(class_f1[0]),
                           "pr_auc": float(average_precision_score(y_va, prob)),
                           "brier": float(np.mean((prob-np.asarray(y_va))**2))})
        if epoch_evaluator is not None:
            extra = epoch_evaluator(prob, epoch)
            if set(extra) & set(record):
                raise ValueError("epoch evaluator must not overwrite tick metrics")
            record.update(extra)
        score = float(record[selection_metric])
        if not np.isfinite(score):
            raise ValueError(f"non-finite epoch selection metric: {selection_metric}")
        records.append(record)
        if checkpoint_dir is not None:
            save(model, checkpoint_dir / f"epoch{epoch:03d}.pt",
                 {"input_size": X_tr.shape[1], "epoch": epoch, "seed": seed,
                  "selection_metric": selection_metric, "source_validation": record})
            (checkpoint_dir / "history.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        if score > best:
            best, best_epoch, since = score, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        if patience and since >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "stopped_epoch": epoch,
                   "best_val_macro_f1": max(f1s), "selected_val_macro_f1": f1s[best_epoch-1],
                   "selection_metric": selection_metric, "best_selection_score": best,
                   "val_macro_f1": f1s, "epoch_metrics": records}


def train_epochs(X, y, epochs: int, seed: int, batch: int = BATCH):
    """배포 모델: 개발 구간 전체로 정해진 epoch 수만큼(검증 없음)."""
    model, opt, crit = _setup(X, y, seed)
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(np.asarray(y), dtype=torch.long)
    for _ in range(epochs):
        _epoch(model, opt, crit, Xt, yt, batch)
    model.eval()
    return model


def finetune(model, X, y, epochs: int, seed: int, lr: float = FINETUNE_LR, batch: int = BATCH):
    """소스 배포 모델의 복사본을 전 층 학습(조기종료 없음). 원래 모델은 바꾸지 않는다."""
    if not np.asarray(y).any():
        raise NoPositiveError("양성 window 없음")
    copy_ = TCNClassifier(input_size=X.shape[1], hidden=getattr(model, "hidden", None))   # nn.utils.weight_norm 모델은 deepcopy 를 못 하므로 같은 층 수의 새 모델에 상태만 옮긴다
    copy_.load_state_dict(model.state_dict())
    ft, opt, crit = _setup(X, y, seed, model=copy_, lr=lr)
    for prm in ft.parameters():
        prm.requires_grad_(True)
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(np.asarray(y), dtype=torch.long)
    for _ in range(epochs):
        _epoch(ft, opt, crit, Xt, yt, batch)
    ft.eval()
    return ft


def predict_proba(model, X) -> np.ndarray:
    """이벤트 확률 [0, 1], window 하나씩(batch 1, 탑재체와 같은 경로)."""
    model.eval()
    out = np.empty(len(X), dtype=np.float64)
    with torch.inference_mode():
        for i in range(len(X)):
            out[i] = torch.softmax(model(torch.as_tensor(X[i:i + 1], dtype=torch.float32)), dim=1)[0, 1].item()
    return out


class TorchModel:
    """ClassifierWrapper.model 로 쓴다: (채널 수, window_len) 배열 → 이벤트 확률."""

    def __init__(self, model):
        self.model = model.eval()

    def __call__(self, w) -> float:
        return float(predict_proba(self.model, np.asarray(w, dtype=np.float32)[None])[0])


class EnsembleModel:
    """보조 조건: fold 모델 확률의 평균. 본 결과에는 쓰지 않는다."""

    def __init__(self, models):
        self.models = [m.eval() for m in models]

    def __call__(self, w) -> float:
        x = np.asarray(w, dtype=np.float32)[None]
        return float(np.mean([predict_proba(m, x)[0] for m in self.models]))


def save(model, path: Path, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    if hasattr(model, "hidden") and "hidden" not in meta:
        meta = {**meta, "hidden": list(model.hidden)}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str),
                                         encoding="utf-8", newline="\n")


def load(path: Path):
    meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    model = TCNClassifier(input_size=int(meta["input_size"]), hidden=meta.get("hidden", (16, 16, 16)))
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval(), meta
