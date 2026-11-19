"""Export a trained ultralytics checkpoint to ONNX with raw head outputs (no decode/NMS in graph).

Outputs (per level P3/8, P4/16): box ltrb distances (4 ch, grid units) and class logits (7 ch).
Also checks decode correctness vs ultralytics and reports FP32 mAP50 on the val split.

Usage (.venv): python det_export.py <weights.pt> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

from det_common import IMG_H, IMG_W, decode, load_gt, load_rgb, map50, nms, val_images


class RawHead(nn.Module):
    def __init__(self, det_model):
        super().__init__()
        self.m = det_model

    def forward(self, x):
        y = []
        layers = self.m.model
        for m in layers[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.m.save else None)
        det = layers[-1]
        feats = [x if j == -1 else y[j] for j in det.f]
        outs = []
        for i in range(det.nl):
            outs += [det.cv2[i](feats[i]), det.cv3[i](feats[i])]
        return tuple(outs)


def to_levels(outs, strides):
    """NCHW torch outputs -> [(box[h,w,4], cls[h,w,nc], stride)] for image 0."""
    lv = []
    for i, s in enumerate(strides):
        b, c = outs[2 * i][0].permute(1, 2, 0).numpy(), outs[2 * i + 1][0].permute(1, 2, 0).numpy()
        lv.append((b, c, s))
    return lv


if __name__ == "__main__":
    weights, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(str(weights))
    model = yolo.model.float().eval().fuse()
    det = model.model[-1]
    assert det.reg_max == 1 and not det.end2end, "pipeline expects reg_max=1, end2end=False"
    strides = det.stride.tolist()
    raw = RawHead(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"fused params {n_params:,} strides {strides}")

    # 1) decode check vs ultralytics' own inference output
    img = load_rgb(val_images()[0])
    x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad():
        ref = model(x)[0][0]  # (4+nc, N): xywh pixels + sigmoid scores
        boxes, scores = decode(to_levels(raw(x), strides))
    ref_xyxy = torch.cat([ref[:2] - ref[2:4] / 2, ref[:2] + ref[2:4] / 2]).T.numpy()
    print("decode max abs diff: boxes %.2e scores %.2e" % (
        np.abs(ref_xyxy - boxes).max(), np.abs(ref[4:].T.numpy() - scores).max()))

    # 2) FP32 mAP50 on val with our evaluator
    preds, gts = [], []
    with torch.no_grad():
        for p in val_images():
            x = torch.from_numpy(load_rgb(p)).permute(2, 0, 1)[None].float() / 255
            preds.append(nms(*decode(to_levels(raw(x), strides))))
            gts.append(load_gt(p))
    m, aps = map50(preds, gts)
    print(f"FP32 val mAP50 {m:.4f} per-class {np.round(aps, 4).tolist()}")

    # 3) ONNX export (NCHW float input 0..1)
    onnx_path = out_dir / "model.onnx"
    names = [f"{k}_p{3 + i}" for i in range(det.nl) for k in ("box", "cls")]
    torch.onnx.export(raw, torch.zeros(1, 3, IMG_H, IMG_W), str(onnx_path), opset_version=17,
                      input_names=["images"], output_names=names, dynamo=False)
    import onnx
    import onnxslim
    onnx.save(onnxslim.slim(onnx.load(str(onnx_path))), str(onnx_path))  # onnx2tf mis-infers layouts on the raw graph
    (out_dir / "strides.txt").write_text(" ".join(str(int(s)) for s in strides))
    print("wrote", onnx_path, names)
