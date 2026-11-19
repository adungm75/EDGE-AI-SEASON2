"""Numpy-only helpers shared by the PyTorch and TFLite detection pipelines:
decode raw head outputs, NMS, ground truth loading and mAP@0.5."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers"
WORK = ROOT / "work"
IMG_W, IMG_H = 320, 240
NC = 7


def load_rgb(path):
    """HWC uint8 RGB image (model input is the native 320x240 frame, no resize)."""
    img = cv2.imread(str(path))
    assert img.shape[:2] == (IMG_H, IMG_W), f"unexpected size {img.shape} for {path}"
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode(levels):
    """levels: list of (box[h,w,4] ltrb distances in grid units, cls[h,w,nc] logits, stride).
    Returns xyxy boxes in pixels [N,4] and class scores [N,nc] (sigmoid)."""
    boxes, scores = [], []
    for box, cls, s in levels:
        h, w = box.shape[:2]
        ax, ay = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        l, t, r, b = (box[..., i] for i in range(4))
        xyxy = np.stack([ax - l, ay - t, ax + r, ay + b], -1) * s
        boxes.append(xyxy.reshape(-1, 4))
        scores.append(cls.reshape(-1, cls.shape[-1]))
    scores = 1.0 / (1.0 + np.exp(-np.concatenate(scores)))
    return np.concatenate(boxes), scores


def nms(boxes, scores, conf=0.001, iou=0.7, max_det=100, max_pre=3000):
    """Per-class greedy NMS (multi-label like ultralytics val). Returns [K,6] x1,y1,x2,y2,score,cls."""
    i, c = np.nonzero(scores > conf)
    if len(i) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    sc = scores[i, c]
    order = np.argsort(-sc)[:max_pre]
    i, c, sc = i[order], c[order], sc[order]
    b = boxes[i].copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, IMG_W)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, IMG_H)
    keep = []
    for cls in np.unique(c):
        idx = np.nonzero(c == cls)[0]
        bb = b[idx]
        # offset trick not needed: NMS within class
        k = cv2.dnn.NMSBoxes(
            [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in bb],
            sc[idx].tolist(), 0.0, iou)
        keep.extend(idx[np.asarray(k).reshape(-1)].tolist())
    keep = np.asarray(keep, dtype=int)
    keep = keep[np.argsort(-sc[keep])][:max_det]
    return np.concatenate([b[keep], sc[keep, None], c[keep, None].astype(np.float32)], 1)


def load_gt(img_path):
    lab = Path(str(img_path).replace("images", "labels")).with_suffix(".txt")
    rows = [list(map(float, l.split())) for l in lab.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    a = np.asarray(rows, dtype=np.float32)
    cx, cy, w, h = a[:, 1] * IMG_W, a[:, 2] * IMG_H, a[:, 3] * IMG_W, a[:, 4] * IMG_H
    return np.stack([a[:, 0], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def box_iou(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), -1)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], -1)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def map50(preds, gts):
    """preds/gts: lists per image ([K,6] x1y1x2y2,score,cls / [M,5] cls,x1y1x2y2).
    COCO-style 101-point interpolated AP at IoU 0.5, averaged over classes present in GT."""
    aps = []
    for cls in range(NC):
        recs, n_gt = [], 0
        for p, g in zip(preds, gts):
            gc = g[g[:, 0] == cls, 1:]
            pc = p[p[:, 5] == cls]
            n_gt += len(gc)
            if len(pc) == 0:
                continue
            pc = pc[np.argsort(-pc[:, 4])]
            tp = np.zeros(len(pc))
            if len(gc):
                iou = box_iou(pc[:, :4], gc)
                used = np.zeros(len(gc), bool)
                for k in range(len(pc)):
                    j = np.argmax(np.where(used, -1, iou[k]))
                    if iou[k, j] >= 0.5 and not used[j]:
                        used[j], tp[k] = True, 1
            recs.extend(zip(pc[:, 4], tp))
        if n_gt == 0:
            continue
        if not recs:
            aps.append(0.0)
            continue
        recs.sort(key=lambda x: -x[0])
        tp = np.cumsum([t for _, t in recs])
        fp = np.cumsum([1 - t for _, t in recs])
        rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
        mrec = np.concatenate([[0.0], rec, [1.0]])
        mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate([[1.0], prec, [0.0]]))))
        x = np.linspace(0, 1, 101)
        aps.append(np.trapezoid(np.interp(x, mrec, mpre), x))
    return float(np.mean(aps)), aps


def val_images():
    return [Path(p) for p in (WORK / "det_val.txt").read_text().splitlines()]


def test_images():
    return sorted((DATA / "test" / "images").glob("*.png"))
