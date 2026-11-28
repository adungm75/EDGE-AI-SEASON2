"""Fine-tune on real OV7670 frames (replicated) mixed with a subset of synthetic/degraded/negative images.
usage: det_real.py name epochs src lr0 realds reps n_syn"""
import random, sys
from pathlib import Path
from ultralytics import YOLO

WORK = Path(__file__).resolve().parent

def lines(p):
    return [l for l in Path(p).read_text().splitlines() if l.strip()]

if __name__ == "__main__":
    name, epochs, src, lr0, realds, reps, n_syn = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
    rng = random.Random(1)
    syn = []
    for f, n in (("det_train.txt", n_syn), ("dom/train.txt", n_syn), ("dom/neg_sub.txt", n_syn // 2)):
        L = lines(WORK / f); rng.shuffle(L); syn += L[:n]
    real = []
    for part in realds.split(","):
        nm, r = part.split(":") if ":" in part else (part, reps)
        real += lines(WORK / nm / "train.txt") * int(r)
    tr = WORK / f"{name}_train.txt"; tr.write_text("\n".join(syn + real))
    val = lines(WORK / "real_f1" / "val.txt")
    va = WORK / f"{name}_val.txt"; va.write_text("\n".join(val))
    yaml = WORK / f"{name}.yaml"
    yaml.write_text(f"train: {tr}\nval: {va}\nnc: 7\nnames: [bottle, cup, phone, book, mouse, box, toy_car]\n")
    model = YOLO(src)
    model.train(data=str(yaml), epochs=epochs, imgsz=320, batch=32, workers=1, device=0,
                project=str(WORK / "runs"), name=name, exist_ok=True, lr0=lr0, warmup_epochs=1,
                close_mosaic=3, patience=100, seed=1, plots=False, amp=False,
                scale=0.7, degrees=25, flipud=0.5, fliplr=0.5, translate=0.2, perspective=0.0005,
                hsv_h=0.03, hsv_s=0.7, hsv_v=0.5)
