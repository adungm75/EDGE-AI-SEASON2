"""Train YOLO detector on the competition data (train/val split 90/10)."""
import random
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers"
WORK = ROOT / "work"


def make_split():
    imgs = sorted((DATA / "train" / "images").glob("*.png"))
    random.Random(42).shuffle(imgs)
    n_val = len(imgs) // 10
    (WORK / "det_val.txt").write_text("\n".join(str(p) for p in imgs[:n_val]))
    (WORK / "det_train.txt").write_text("\n".join(str(p) for p in imgs[n_val:]))
    names = (DATA / "classes.txt").read_text().split()
    yaml = WORK / "det_data.yaml"
    yaml.write_text(
        f"train: {WORK / 'det_train.txt'}\nval: {WORK / 'det_val.txt'}\n"
        f"nc: {len(names)}\nnames: {names}\n"
    )
    return yaml


if __name__ == "__main__":
    # defaults = final submitted recipe (trained from scratch, no pretrained weights)
    model_name = sys.argv[1] if len(sys.argv) > 1 else "det_models/B_dw.yaml"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 320
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    yaml = make_split()
    model = YOLO(model_name)
    model.train(
        data=str(yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=0,
        project=str(WORK / "runs"),
        name=f"{Path(model_name).stem}_{imgsz}_b{batch}",
        exist_ok=True,
        close_mosaic=15,
        patience=50,
        seed=42,
        plots=True,
    )
