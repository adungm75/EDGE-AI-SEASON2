"""Assemble submission.csv from the two INT8 TFLite models' predictions and validate the format.

Inputs:  <exp_dir>/det_test_pred.json        (from: det_tflite.py test <exp_dir>)
         intent_out/intent_pred_tflite.csv   (from: intent_tflite.py full)
Usage (.venv or .venv_tf): python make_submission_tflite.py <exp_dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "egde-ai-challenge-2026-lan-2-qualifiers"
WORK = ROOT / "work"
LABELS = {"COUNT", "EXIST", "LIST", "LOCATION", "OUT_OF_SCOPE"}

if __name__ == "__main__":
    exp = Path(sys.argv[1])
    sub = pd.read_csv(DATA / "sample_submission.csv")
    det = json.loads((exp / "det_test_pred.json").read_text())
    intent = pd.read_csv(WORK / "intent_out" / "intent_pred_tflite.csv").set_index("question_id").pred

    is_det = sub.task_type == "DETECTION"
    assert set(sub.sample_id[is_det]) == set(det), "detection ids mismatch"
    assert set(sub.sample_id[~is_det]) == set(intent.index), "intent ids mismatch"
    sub.loc[is_det, "prediction"] = sub.sample_id[is_det].map(lambda k: json.dumps(det[k], separators=(",", ":")))
    sub.loc[~is_det, "prediction"] = sub.sample_id[~is_det].map(intent)

    # format checks per the rules (IV.2)
    assert sub.sample_id.is_unique and len(sub) == 8000
    for s in sub.prediction[is_det]:
        boxes = json.loads(s)
        assert len(boxes) <= 100
        for b in boxes:
            x1, y1, x2, y2 = b["bbox"]
            assert set(b) == {"class_id", "score", "bbox"} and 0 <= b["class_id"] <= 6 and 0 <= b["score"] <= 1
            assert 0 <= x1 <= x2 <= 320 and 0 <= y1 <= y2 <= 240
    assert set(sub.prediction[~is_det]) <= LABELS

    out = ROOT / "submission.csv"
    sub.to_csv(out, index=False)
    n = sum(len(v) for v in det.values())
    print(f"wrote {out}: {len(sub)} rows | {n} boxes ({n / len(det):.1f}/img) | "
          f"empty images {sum(len(v) == 0 for v in det.values())} | intent {sub.prediction[~is_det].value_counts().to_dict()}")
