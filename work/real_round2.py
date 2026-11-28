"""Round-2 labels: COCO-clean labels + box from a round-1 model; book boxes covering a box are dropped."""
import glob, json, sys
from pathlib import Path
from ultralytics import YOLO
R = Path(__file__).resolve().parent
model = YOLO(sys.argv[1]); th = float(sys.argv[2]); out = sys.argv[3]
cl = json.loads((R / "real_clean.json").read_text()); man = json.loads((R / "manual_box.json").read_text())

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)

res = {}
for k in sorted(cl):
    if k in man: boxes = [man[k]]; scs = [1.0]
    else:
        r = model.predict(str(R / "real" / k), conf=th, imgsz=320, verbose=False)[0]
        boxes = [b for b, c in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist()) if int(c) == 5]; scs = [sc for sc, c in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist()) if int(c) == 5]
    v = [x for x in cl[k] if x[0] != 5 and not (x[0] == 3 and any(iou(x[2:], b) > 0.25 for b in boxes))]
    v += [[5, sc] + b for sc, b in zip(scs, boxes)]
    res[k] = v
Path(R / out).write_text(json.dumps(res))
print(sum(1 for v in res.values() for x in v if x[0] == 5), "boxes")
