"""Host test of TCN weight-table upload: builds core/sep_tcn.c with gcc, loads weight blobs and compares scores with the built-in weights and torch.

가중치 표 올리기 호스트 시험(가중치도 운용점 표처럼 TC 로 올려 펌웨어를 다시 굽지 않게 한다).
core/sep_tcn.c 의 sep_tcn_load 를 호스트 gcc(보드와 같은 -ffp-contract=off)로 빌드해 세 가지를 본다.
  1 같은 가중치: 배포 모델(시드 0, tcn_weights.h 의 원본)을 표로 내보내 올리면 점수가 컴파일된 기본값과 비트까지 같다.
  2 다른 가중치: CRaTER 2024 파인튜닝 모델(원고 표 6)을 올리면 점수가 torch 와 같다(|Δp| 상한), 기본값으로 되돌리면 다시 비트까지 같다.
  3 망가진 표: 자료 한 바이트를 바꾸면 CRC 로 거부(-6)하고 기본값 그대로.
Usage(sem2 에서): python code/mcu/check_weights.py
Output: code/mcu/work/weights_check.json, 가중치 표 code/mcu/work/weights_<이름>.bin
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_tcn_c as EX  # noqa: E402

ACTA = _EW / "sem2"
WORK = HERE / "work"
GCC = os.environ.get("GCC", "gcc")
DEPLOY = ACTA / "data/bundles/final/always_on_classifier/deploy.pt"   # 배포 묶음의 가중치
CRATER = _EW / "other_detectors/results/transfer_hand_1202/2639264e_dev/ft_CRaTER_y2024k24_s0.pt"   # 원고 표 6 의 CRaTER 2024 파인튜닝(시드 0)


def build():
    exe = WORK / "check_weights_host.exe"
    cmd = [GCC, "-std=c99", "-O2", "-ffp-contract=off", "-Wall", f"-I{HERE / 'core'}", "-o", str(exe),
           str(HERE / "check_weights_host.c"), str(HERE / "core" / "sep_tcn.c"), "-lm"]
    subprocess.run(cmd, check=True)
    return exe


def run(exe, blob, z):
    zf, of = WORK / "w_z.bin", WORK / "w_out.bin"
    z.astype("<f4").tofile(zf)
    r = subprocess.run([str(exe), str(blob), str(zf), str(of)], capture_output=True, text=True, check=True)
    raw = of.read_bytes()
    rc = int(np.frombuffer(raw[:4], "<i4")[0])
    p = np.frombuffer(raw[4:], "<f4").reshape(3, len(z))
    return rc, p, r.stdout.strip()


def main():
    import torch
    import tcn
    WORK.mkdir(parents=True, exist_ok=True)
    exe = build()
    man = json.loads((HERE / "export_manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(DEPLOY.read_bytes()).hexdigest() == man["source_sha256"], "tcn_weights.h 가 시드 0 배포 모델에서 온 것이 아님"
    rng = np.random.default_rng(0)
    z = np.clip(rng.normal(0, 2.5, (2000, 40)), -10, 10).astype(np.float32)
    out = {}
    # 1 같은 가중치
    b_dep = EX.write_blob(DEPLOY, WORK / "weights_deploy_seed0.bin")
    rc, p, msg = run(exe, WORK / "weights_deploy_seed0.bin", z)
    out["same_weights"] = dict(rc=rc, bytes=len(b_dep), loaded_equals_builtin_bitwise=bool(np.array_equal(p[0].view("<u4"), p[1].view("<u4"))),
                               restored_equals_builtin_bitwise=bool(np.array_equal(p[0].view("<u4"), p[2].view("<u4"))), host=msg)
    # 2 다른 가중치(CRaTER 파인튜닝)
    EX.write_blob(CRATER, WORK / "weights_crater_2024_seed0.bin")
    rc, p, msg = run(exe, WORK / "weights_crater_2024_seed0.bin", z)
    model, _ = tcn.load(CRATER)
    model.eval()
    with torch.inference_mode():
        pt = torch.softmax(model(torch.from_numpy(z[:, None, :])), dim=1)[:, 1].numpy()
    out["other_weights"] = dict(rc=rc, source=str(CRATER.relative_to(_EW)).replace("\\", "/"), max_abs_diff_vs_torch=float(np.max(np.abs(p[1] - pt))),
                                differs_from_builtin=bool(np.any(p[1] != p[0])), restored_equals_builtin_bitwise=bool(np.array_equal(p[0].view("<u4"), p[2].view("<u4"))),
                                host=msg)
    # 3 망가진 표
    bad = bytearray(b_dep)
    bad[100] ^= 0x01
    (WORK / "weights_corrupt.bin").write_bytes(bytes(bad))
    rc, p, msg = run(exe, WORK / "weights_corrupt.bin", z)
    out["corrupt"] = dict(rc=rc, rejected=rc == -6, still_builtin_bitwise=bool(np.array_equal(p[0].view("<u4"), p[1].view("<u4"))), host=msg)
    ok = (out["same_weights"]["rc"] == 0 and out["same_weights"]["loaded_equals_builtin_bitwise"] and out["same_weights"]["restored_equals_builtin_bitwise"]
          and out["other_weights"]["rc"] == 0 and out["other_weights"]["max_abs_diff_vs_torch"] < 1e-5 and out["other_weights"]["differs_from_builtin"]
          and out["other_weights"]["restored_equals_builtin_bitwise"] and out["corrupt"]["rejected"] and out["corrupt"]["still_builtin_bitwise"])
    out["pass"] = bool(ok)
    (WORK / "weights_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
