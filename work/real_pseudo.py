"""Pseudo-label real OV7670 frames: COCO teacher for 5 classes, own F2 detector for box."""
import glob, json, sys
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
COCO = {39: 0, 41: 1, 67: 2, 73: 3, 64: 4}  # bottle cup phone book mouse -> our ids
BOX = 5

def main():
    imgs = sorted(glob.glob(str(ROOT / "real" / "*.jpg")))
    teacher = YOLO("yolov8x.pt")
    own = YOLO(str(ROOT / "exp_F2" / "best.pt"))
    out = {}
    for f in imgs:
        d = []
        r = teacher.predict(f, conf=0.15, imgsz=640, verbose=False)[0]
        for b, c, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            if int(c) in COCO:
                d.append([COCO[int(c)], s] + b)
        r = own.predict(f, conf=0.3, imgsz=320, verbose=False)[0]
        for b, c, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            if int(c) == BOX:
                d.append([BOX, s] + b)
        out[Path(f).name] = d
    (ROOT / "real_pseudo.json").write_text(json.dumps(out))
    print(len(out), sum(len(v) for v in out.values()))

if __name__ == "__main__":
    main()
