"""ONNX -> TF SavedModel (onnx2tf) -> TFLite full-INT8, then evaluate / predict with the .tflite.

Usage (.venv_tf):
  python det_tflite.py convert <exp_dir>        # builds <exp_dir>/detector_int8.tflite, prints ops/params/size
  python det_tflite.py val <exp_dir>            # mAP50 of the INT8 model on the val split
  python det_tflite.py test <exp_dir>           # predictions on test images -> <exp_dir>/det_test_pred.json
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from det_common import DATA, decode, load_gt, load_rgb, map50, nms, test_images, val_images


def rep_images(n=300, seed=0):
    val = {str(p) for p in val_images()}
    imgs = [p for p in sorted((DATA / "train" / "images").glob("*.png")) if str(p) not in val]
    random.Random(seed).shuffle(imgs)
    return imgs[:n]


def ensure_onnx2tf_sample():
    """onnx2tf loads a 20x128x128x3 sample from cwd (its download URL is broken); build it from train images."""
    f = Path("calibration_image_sample_data_20x128x128x3_float32.npy")
    if not f.exists():
        import cv2
        imgs = sorted((DATA / "train" / "images").glob("*.png"))[:20]
        np.save(f, np.stack([cv2.resize(load_rgb(p), (128, 128)) for p in imgs]).astype(np.float32) / 255.0)


def convert(exp):
    import onnx2tf
    ensure_onnx2tf_sample()
    sm = exp / "saved_model"
    onnx2tf.convert(input_onnx_file_path=str(exp / "model.onnx"), output_folder_path=str(sm),
                    non_verbose=True, copy_onnx_input_output_names_to_tflite=True)
    conv = tf.lite.TFLiteConverter.from_saved_model(str(sm))
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    reps = rep_images()
    conv.representative_dataset = lambda: ([load_rgb(p)[None].astype(np.float32) / 255.0] for p in reps)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    blob = conv.convert()
    out = exp / "detector_int8.tflite"
    out.write_bytes(blob)
    report(out)


def report(path):
    it = tf.lite.Interpreter(model_path=str(path), experimental_op_resolver_type=
                             tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    ops = it._get_ops_details()
    produced = {t for o in ops for t in o["outputs"]} | {d["index"] for d in it.get_input_details()}
    const = {t for o in ops for t in o["inputs"] if t >= 0 and t not in produced}
    shapes = {t["index"]: t["shape"] for t in it.get_tensor_details()}
    n_par = int(sum(np.prod(shapes[t]) for t in const))
    print(f"file {path.stat().st_size:,} bytes | params (constant tensors) {n_par:,} | "
          f"ops {sorted({o['op_name'] for o in ops})}")
    print("inputs", [(d["name"], d["shape"].tolist(), d["dtype"].__name__, d["quantization"]) for d in it.get_input_details()])
    print("outputs", [(d["name"], d["shape"].tolist(), d["dtype"].__name__) for d in it.get_output_details()])


class Detector:
    def __init__(self, path):
        self.it = tf.lite.Interpreter(model_path=str(path), num_threads=4)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.outs = self.it.get_output_details()
        strides = [int(s) for s in (Path(path).parent / "strides.txt").read_text().split()]
        # map outputs by shape: (h,w) -> stride, channels 4 -> box, else cls
        h_in = self.inp["shape"][1]
        self.meta = []
        for d in self.outs:
            h, c = d["shape"][1], d["shape"][3]
            s = h_in // h
            assert s in strides, (d["shape"], strides)
            self.meta.append((s, "box" if c == 4 else "cls", d))

    def raw(self, rgb):
        s, z = self.inp["quantization"]
        q = np.clip(np.round(rgb.astype(np.float32) / 255.0 / s + z), -128, 127).astype(np.int8)
        self.it.set_tensor(self.inp["index"], q[None])
        self.it.invoke()
        lv = {}
        for st, kind, d in self.meta:
            qs, qz = d["quantization"]
            lv.setdefault(st, {})[kind] = (self.it.get_tensor(d["index"])[0].astype(np.float32) - qz) * qs
        return [(lv[st]["box"], lv[st]["cls"], st) for st in sorted(lv)]

    def __call__(self, rgb, **kw):
        return nms(*decode(self.raw(rgb)), **kw)


if __name__ == "__main__":
    mode, exp = sys.argv[1], Path(sys.argv[2])
    if mode == "convert":
        convert(exp)
    elif mode == "val":
        det = Detector(exp / "detector_int8.tflite")
        for conf in (0.001, 0.01):
            preds, gts = [], []
            for p in val_images():
                preds.append(det(load_rgb(p), conf=conf))
                gts.append(load_gt(p))
            m, aps = map50(preds, gts)
            print(f"INT8 val mAP50 {m:.4f} (conf {conf}) per-class {np.round(aps, 4).tolist()} "
                  f"boxes/img {np.mean([len(x) for x in preds]):.1f}")
    elif mode == "test":
        det = Detector(exp / "detector_int8.tflite")
        conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
        out = {}
        for p in test_images():
            r = det(load_rgb(p), conf=conf)
            out[p.stem] = [{"class_id": int(c), "score": round(float(s), 4),
                            "bbox": [round(float(v), 1) for v in (x1, y1, x2, y2)]}
                           for x1, y1, x2, y2, s, c in r]
        (exp / "det_test_pred.json").write_text(json.dumps(out, separators=(",", ":")))
        print("test images", len(out), "boxes/img", np.mean([len(v) for v in out.values()]).round(2))
