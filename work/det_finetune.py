"""Fine-tune the submitted detector for the real OV7670 domain: original + degraded images, stronger scale/rotation/flip."""
import sys
from pathlib import Path

from ultralytics import YOLO

WORK = Path(__file__).resolve().parent
if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "F1_dom"
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 35
    src = sys.argv[3] if len(sys.argv) > 3 else str(WORK / "exp_B" / "best_ep155.pt")
    yaml = WORK / "det_data_dom.yaml"
    yaml.write_text(
        f"train: [{WORK / 'det_train.txt'}, {WORK / 'dom' / 'train.txt'}, {WORK / 'dom' / 'neg_sub.txt'}]\n"
        f"val: [{WORK / 'det_val.txt'}, {WORK / 'dom' / 'val.txt'}]\n"
        "nc: 7\nnames: [bottle, cup, phone, book, mouse, box, toy_car]\n")
    model = YOLO(src)
    model.train(data=str(yaml), epochs=epochs, imgsz=320, batch=32, workers=1, device=0,
                project=str(WORK / "runs"), name=name, exist_ok=True, lr0=float(sys.argv[4]) if len(sys.argv) > 4 else 0.004, warmup_epochs=1,
                close_mosaic=8, patience=100, seed=1, plots=False, amp=False,
                scale=0.9, degrees=20, flipud=0.3, translate=0.2, perspective=0.0005,
                hsv_s=0.7, hsv_v=0.5)
