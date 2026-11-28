"""Hard negatives: DTD texture photos -> random crop/zoom/flip -> 320x240 -> OV7670-like degradation, empty label files."""
import random
from pathlib import Path

import cv2

from dom_make import WORK, degrade

SRC = WORK.parent / "ext" / "dtd" / "dtd" / "images"
OUT = WORK / "dom" / "neg"
(OUT / "images").mkdir(parents=True, exist_ok=True)
(OUT / "labels").mkdir(parents=True, exist_ok=True)
files = sorted(SRC.glob("*/*.jpg"))
rng = random.Random(7)
rng.shuffle(files)
n = 0
for i, f in enumerate(files):
    img = cv2.imread(str(f))
    if img is None:
        continue
    h, w = img.shape[:2]
    for v in range(2):                                   # 2 variants per photo
        z = rng.uniform(0.25, 1.0)                       # crop size fraction -> varied texture scale
        cw, ch = max(32, int(w * z)), max(24, int(h * z * 0.75 / 0.75))
        ch = min(h, int(cw * 0.75)); cw = min(w, int(ch / 0.75))
        x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
        c = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (320, 240), interpolation=cv2.INTER_AREA if cw > 320 else cv2.INTER_LINEAR)
        if rng.random() < 0.5:
            c = c[:, ::-1]
        if rng.random() < 0.5:
            c = c[::-1]
        c = degrade(c.copy(), rng) if rng.random() < 0.8 else c
        name = f"neg{i:05d}_{v}"
        cv2.imwrite(str(OUT / "images" / f"{name}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (OUT / "labels" / f"{name}.txt").write_text("")
        n += 1
(WORK / "dom" / "neg.txt").write_text("\n".join(str(p) for p in sorted((OUT / "images").glob("*.jpg"))))
print("negatives", n)
