"""Compare INT8 detectors: synthetic val mAP50, degraded val mAP50, and detections on the 4 real OV7670 sample frames.
Run in .venv_tf:  python eval_dom.py exp_B exp_F1 ..."""
import sys
from pathlib import Path

import cv2
import numpy as np

from det_common import load_gt, load_rgb, map50, val_images
from det_tflite import Detector

N = ["bottle", "cup", "phone", "book", "mouse", "box", "toy_car"]
WORK = Path(__file__).resolve().parent
ASSETS = WORK.parent / "firmware" / "assets"
TRUTH = {"camera_floor_tiles.jpg": [], "camera_phone.jpg": ["phone"]}   # only the two frames with unambiguous labels

for exp in sys.argv[1:]:
    det = Detector(WORK / exp / "detector_int8.tflite")
    out = []
    for tag, dom in (("val", False), ("val-degraded", True)):
        preds, gts = [], []
        for p in val_images()[:300]:
            if dom:
                q = WORK / "dom" / "val" / "images" / f"{p.stem}_d0.jpg"
                img = cv2.cvtColor(cv2.imread(str(q)), cv2.COLOR_BGR2RGB)
            else:
                img = load_rgb(p)
            preds.append(det(img, conf=0.001))
            gts.append(load_gt(p))
        out.append(f"{tag} mAP50 {map50(preds, gts)[0]:.4f}")
    print(exp, "|", " | ".join(out))
    for f in sorted(ASSETS.glob("camera_*.jpg")):
        im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        r = det(im, conf=0.4, iou=0.5)
        print("  ", f.name, "expect", TRUTH.get(f.name, "?"), "->", [(N[int(c)], round(float(s), 2)) for *_, s, c in r])
