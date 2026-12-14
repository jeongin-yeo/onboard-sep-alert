"""Export the deployed TCN checkpoint (.pt) to a C header of folded float32 weights (tcn_weights.h) or to an uploadable weight-table blob.

MCU(Pixhawk 6X FMU, Cortex-M7) 실측용 TCN 내보내기.
배포 모델(.pt)의 weight_norm 을 접어(w = g · v / ‖v‖, 출력 채널마다) 평범한 float32 배열로 C 헤더(tcn_weights.h)에 쓴다.
같은 접은 가중치로 numpy 기준 계산(ref_forward)을 하고 torch 와 확률이 같은지 먼저 확인한다(C 구현은 check_weights.py 가 torch 와 대조).
층 구조(tcn.TemporalBlock): conv1(dilation d, causal) → ReLU → conv2 → ReLU, 잔차(첫 층만 1×1 conv) 더한 뒤 ReLU, d = 1, 2, 4, 8.
분류 head: 마지막 tick 은닉 상태 → 선형 2 클래스 → softmax 의 1번 = 이벤트 확률. dropout 은 추론에서 없음.
Usage (from sem2/): python code/mcu/export_tcn_c.py [deploy.pt]     (기본: data/bundles/final/always_on_classifier/deploy.pt)
       python code/mcu/export_tcn_c.py --blob <체크포인트.pt> <출력.bin>   (궤도에서 올리는 가중치 표, core/sep_tcn.c 형식)
Output: code/mcu/tcn_weights.h, code/mcu/export_manifest.json
"""
from __future__ import annotations
import sys as _sys  # code/lib 를 찾게 한다. 경로는 저장소 뿌리(_EW) 기준
from pathlib import Path as _Path
_EW = next(_q for _q in _Path(__file__).resolve().parents if (_q / "CITATION.cff").is_file())
for _d in (_EW / "other_detectors/code/lib", _EW / "sem2/code/lib"):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ACTA = (_EW / "sem2")
sys.path.insert(0, str(ACTA))
DEFAULT = ACTA / "data/bundles/final/always_on_classifier/deploy.pt"   # 배포 묶음의 가중치(시드 0, sha256 은 export_manifest.json 에)


def folded(conv):
    """weight_norm 접기: (out, in, k) float32."""
    if hasattr(conv, "weight_g"):
        g, v = conv.weight_g.detach().double().numpy(), conv.weight_v.detach().double().numpy()
        w = g * v / np.sqrt((v ** 2).sum(axis=(1, 2), keepdims=True))
    else:
        w = conv.weight.detach().double().numpy()
    return w.astype(np.float32), conv.bias.detach().numpy().astype(np.float32)


def layers_of(model):
    out = []
    for i, blk in enumerate(model.tcn):
        w1, b1 = folded(blk.conv1)
        w2, b2 = folded(blk.conv2)
        ds = folded(blk.downsample) if blk.downsample is not None else (None, None)
        out.append(dict(dil=int(blk.conv1.dilation[0]), w1=w1, b1=b1, w2=w2, b2=b2, wd=ds[0], bd=ds[1]))
    fw = model.fc.weight.detach().numpy().astype(np.float32)
    fb = model.fc.bias.detach().numpy().astype(np.float32)
    return out, fw, fb


def conv(x, w, b, d):
    """x (cin, T), w (cout, cin, k), causal dilated conv(왼쪽 0 padding) → (cout, T)."""
    cout, cin, k = w.shape
    T = x.shape[1]
    y = np.repeat(b[:, None].astype(np.float64), T, axis=1)
    for j in range(k):
        sh = (k - 1 - j) * d
        xs = np.zeros_like(x, dtype=np.float64)
        xs[:, sh:] = x[:, :T - sh] if sh else x
        y += w[:, :, j].astype(np.float64) @ xs
    return y


def ref_forward(layers, fw, fb, z):
    """z (T,) → 이벤트 확률(float64 기준 계산)."""
    h = np.asarray(z, dtype=np.float64)[None, :]
    for L in layers:
        a = np.maximum(conv(h, L["w1"], L["b1"], L["dil"]), 0)
        a = np.maximum(conv(a, L["w2"], L["b2"], L["dil"]), 0)
        r = h if L["wd"] is None else conv(h, L["wd"], L["bd"], 1)
        h = np.maximum(a + r, 0)
    logit = fw.astype(np.float64) @ h[:, -1] + fb
    return float(1.0 / (1.0 + np.exp(logit[0] - logit[1])))


def c_array(name, a):
    flat = np.asarray(a, dtype=np.float32).ravel()
    body = ",\n  ".join(", ".join(f"{v:.9e}f" for v in flat[i:i + 6]) for i in range(0, len(flat), 6))
    return f"static const float {name}[{len(flat)}] = {{\n  {body}\n}};\n"


def blob_bytes(layers, fw, fb, T):
    """가중치 표(core/sep_tcn.c sep_tcn_load 형식): "SEPW" | u16 판 1 | u16 창 | u8 층 | u8 채널 | u8 커널 | u8 입력 | u32 개수 |
    u32 CRC32(자료 바이트, zlib 과 같은 식 = sep_crc32) | float32 작은 끝 — tcn_weights.h 배열과 같은 순서·같은 float32 값."""
    import struct
    import zlib
    parts = []
    for L in layers:
        parts += [L["w1"], L["b1"], L["w2"], L["b2"]]
        if L["wd"] is not None:
            parts += [L["wd"], L["bd"]]
    parts += [fw, fb]
    data = np.concatenate([np.asarray(a, dtype="<f4").ravel() for a in parts]).tobytes()
    ch, k, cin = int(layers[0]["w1"].shape[0]), int(layers[0]["w1"].shape[2]), int(layers[0]["w1"].shape[1])
    head = b"SEPW" + struct.pack("<HHBBBBII", 1, T, len(layers), ch, k, cin, len(data) // 4, zlib.crc32(data) & 0xFFFFFFFF)
    return head + data


def write_blob(pt, out):
    """체크포인트(.pt) → 가중치 표 파일. 보드: SD 에 두고 'sep_core_bench weights load <파일>'."""
    import tcn
    model, meta = tcn.load(pt)
    layers, fw, fb = layers_of(model)
    b = blob_bytes(layers, fw, fb, int(meta.get("window_len", 40)))
    Path(out).write_bytes(b)
    return b


def main(pt):
    import torch, tcn
    model, meta = tcn.load(pt)
    model.eval()
    layers, fw, fb = layers_of(model)
    T = int(meta.get("window_len", 40))
    rng = np.random.default_rng(0)
    zs = np.clip(rng.normal(0, 2.5, (200, T)), -10, 10).astype(np.float32)
    with torch.inference_mode():
        pt_p = torch.softmax(model(torch.from_numpy(zs[:, None, :])), dim=1)[:, 1].numpy()
    ref_p = np.array([ref_forward(layers, fw, fb, z) for z in zs])
    err = float(np.max(np.abs(ref_p - pt_p)))
    assert err < 1e-5, f"numpy 기준 계산과 torch 가 다르다: {err}"
    ch = int(layers[0]["w1"].shape[0])
    lines = ["/* tcn_weights.h -- export_tcn_c.py 가 만든 파일(손으로 고치지 말 것). weight_norm 을 접은 float32 가중치. */",
             "#ifndef TCN_WEIGHTS_H", "#define TCN_WEIGHTS_H", "",
             f"#define TCN_WINDOW {T}", f"#define TCN_LEVELS {len(layers)}", f"#define TCN_CH {ch}",
             f"#define TCN_K {int(layers[0]['w1'].shape[2])}", f"#define TCN_IN {int(layers[0]['w1'].shape[1])}", ""]
    for i, L in enumerate(layers):
        lines.append(c_array(f"TCN_L{i}_W1", L["w1"]) + c_array(f"TCN_L{i}_B1", L["b1"]) +
                     c_array(f"TCN_L{i}_W2", L["w2"]) + c_array(f"TCN_L{i}_B2", L["b2"]))
        if L["wd"] is not None:
            lines.append(c_array(f"TCN_L{i}_WD", L["wd"]) + c_array(f"TCN_L{i}_BD", L["bd"]))
    lines.append(c_array("TCN_FC_W", fw) + c_array("TCN_FC_B", fb))
    lines.append("static const int TCN_DIL[TCN_LEVELS] = {" + ", ".join(str(L["dil"]) for L in layers) + "};")
    lines.append(f"#define TCN_PARAMS {int(sum(L['w1'].size + L['b1'].size + L['w2'].size + L['b2'].size + (0 if L['wd'] is None else L['wd'].size + L['bd'].size) for L in layers) + fw.size + fb.size)}")
    lines += ["", "#endif", ""]
    (HERE / "tcn_weights.h").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    n_par = sum(L["w1"].size + L["b1"].size + L["w2"].size + L["b2"].size + (0 if L["wd"] is None else L["wd"].size + L["bd"].size)
                for L in layers) + fw.size + fb.size
    macs = sum(T * (L["w1"].size + L["w2"].size + (0 if L["wd"] is None else L["wd"].size)) for L in layers) + fw.size
    man = {"source": str(Path(pt).resolve().relative_to(ACTA)).replace("\\", "/"),
           "source_sha256": hashlib.sha256(Path(pt).read_bytes()).hexdigest(), "window_len": T, "levels": len(layers),
           "channels": ch, "dilations": [L["dil"] for L in layers], "params_folded": int(n_par), "bytes_fp32": int(4 * n_par),
           "macs_per_inference_full_window": int(macs), "numpy_vs_torch_max_abs_diff": err}
    (HERE / "export_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--blob":                  # --blob <체크포인트.pt> <출력.bin>
        b = write_blob(sys.argv[2], sys.argv[3])
        print(f"{sys.argv[3]}: {len(b)} B")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
