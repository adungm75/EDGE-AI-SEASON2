"""Build a YOLO dataset from real OV7670 frames and a label json.
usage: real_build.py labels.json out_name ids(comma list or 'all') [val_every]"""
import json, shutil, sys
from pathlib import Path
R = Path(__file__).resolve().parent
lab_json, name, ids = sys.argv[1], sys.argv[2], sys.argv[3]
val_every = int(sys.argv[4]) if len(sys.argv) > 4 else 0
d = json.loads((R / lab_json).read_text())
keys = sorted(d) if ids == "all" else [f"r{int(i):04d}.jpg" for i in ids.split(",")]
root = R / name
for s in ("train", "val"):
    for t in ("images", "labels"):
        (root / s / t).mkdir(parents=True, exist_ok=True)
tr, va = [], []
for n, k in enumerate(keys):
    if k not in d: continue
    s = "val" if val_every and n % val_every == 0 else "train"
    shutil.copy(R / "real" / k, root / s / "images" / k)
    lines = []
    for c, sc, x1, y1, x2, y2 in d[k]:
        lines.append(f"{c} {(x1+x2)/2:.5f} {(y1+y2)/2:.5f} {x2-x1:.5f} {y2-y1:.5f}")
    (root / s / "labels" / (k[:-4] + ".txt")).write_text("\n".join(lines))
    (tr if s == "train" else va).append(str((root / s / "images" / k)))
(root / "train.txt").write_text("\n".join(tr)); (root / "val.txt").write_text("\n".join(va))
print(len(tr), len(va))
