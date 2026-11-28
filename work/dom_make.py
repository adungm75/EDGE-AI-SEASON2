"""Build OV7670-like degraded copies of the competition images (labels copied unchanged).
  work/dom/train/{images,labels}  from det_train.txt  (2 variants per image -> seed offsets)
  work/dom/val/{images,labels}    from det_val.txt    (1 fixed variant, robustness proxy)
"""
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path(__file__).resolve().parent


def degrade(img, rng):
    """img: BGR uint8 320x240 -> BGR uint8, mimicking a cheap OV7670 frame (cast, low contrast, blur, noise, JPEG)."""
    x = img.astype(np.float32) / 255.0
    # colour cast + white balance error
    x *= np.array([rng.uniform(0.85, 1.15), rng.uniform(0.9, 1.1), rng.uniform(0.85, 1.15)], np.float32)
    # exposure / contrast / gamma (washed-out look)
    x = (x - 0.5) * rng.uniform(0.6, 1.1) + 0.5 + rng.uniform(-0.08, 0.2)
    x = np.clip(x, 0, 1) ** rng.uniform(0.75, 1.3)
    # desaturation (CMOS colour matrix error)
    g = x.mean(2, keepdims=True)
    x = g + (x - g) * rng.uniform(0.5, 1.2)
    # vignette
    if rng.random() < 0.5:
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        x *= (1 - rng.uniform(0.05, 0.3) * r ** 2)[..., None]
    x = np.clip(x, 0, 1)
    # blur (soft lens) via down/up-scale or gaussian
    if rng.random() < 0.7:
        if rng.random() < 0.5:
            k = rng.choice([3, 5])
            x = cv2.GaussianBlur(x, (k, k), rng.uniform(0.6, 1.4))
        else:
            s = rng.uniform(0.5, 0.8)
            x = cv2.resize(cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                           (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    # sensor noise (luma + chroma)
    n = np.random.default_rng(rng.randrange(1 << 30))
    sig = rng.uniform(0.003, 0.025)
    x = x + n.normal(0, sig, x.shape).astype(np.float32) + n.normal(0, sig * 0.5, (*x.shape[:2], 1)).astype(np.float32)
    # RGB565 quantisation
    out = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    out = np.stack([out[..., 0] >> 3 << 3, out[..., 1] >> 2 << 2, out[..., 2] >> 3 << 3], -1)
    # JPEG artefacts
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 75)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def build(list_file, out, variants, seed):
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in list_file.read_text().splitlines()]
    for i, p in enumerate(paths):
        lab = p.parent.parent / "labels" / (p.stem + ".txt")
        for v in range(variants):
            rng = random.Random(seed * 1000003 + i * 7 + v)
            name = f"{p.stem}_d{v}"
            cv2.imwrite(str(out / "images" / f"{name}.jpg"), degrade(cv2.imread(str(p)), rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
            shutil.copy(lab, out / "labels" / f"{name}.txt")
    (out.parent / f"{out.name}.txt").write_text("\n".join(str(q) for q in sorted((out / "images").glob("*.jpg"))))
    print(out, len(paths) * variants)


if __name__ == "__main__":
    build(WORK / "det_train.txt", WORK / "dom" / "train", 2, 1)
    build(WORK / "det_val.txt", WORK / "dom" / "val", 1, 2)
