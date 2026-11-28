"""TextCNN (Keras) -> TFLite full-INT8. Accuracy is measured on the .tflite itself.

Run with .venv_tf (Python 3.12 + TensorFlow):
  python intent_tflite.py cv     # compare configs on template-grouped hold-out folds (clean + perturbed)
  python intent_tflite.py full   # train chosen config on all data, export, predict test with the tflite
  python intent_tflite.py predict  # predict test with the saved tflite + vocab (no training)
"""
import json
import sys

import numpy as np
import tensorflow as tf
from sklearn.model_selection import GroupKFold

from intent_common import LABELS, ROOT, augment, load

tf.config.threading.set_intra_op_parallelism_threads(3)
tf.config.threading.set_inter_op_parallelism_threads(1)

MAXLEN = 24
PAD, UNK = 0, 1
OUT = ROOT / "work" / "intent_out"
OUT.mkdir(exist_ok=True)

CONFIGS = {
    "v1_base": dict(mask=False, ls=0.0, ins=0.0),
    "v2_mask_ls": dict(mask=True, ls=0.1, ins=0.0),
    "v3_mask_ls_ins": dict(mask=True, ls=0.1, ins=0.3),
}
FINAL = "v3_mask_ls_ins"


def build_vocab(texts):
    words = sorted({w for t in texts for w in t.split()})
    return {w: i + 2 for i, w in enumerate(words)}


def encode(texts, vocab):
    x = np.zeros((len(texts), MAXLEN), dtype=np.int32)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, UNK) for w in t.split()][:MAXLEN]
        x[i, :len(ids)] = ids
    return x


class Lookup(tf.keras.layers.Layer):
    """Row lookup with a plain tf.gather. keras Embedding adds negative-index handling (LESS/SELECT_V2 on int32),
    which TFLite Micro cannot run; this lowers to a bare GATHER."""

    def __init__(self, vocab_size, dim, init=None, trainable=True, **kw):
        super().__init__(**kw)
        self.v, self.d, self.init, self.tr = vocab_size, dim, init, trainable

    def build(self, shape):
        ini = tf.keras.initializers.Constant(self.init) if self.init is not None else "uniform"
        self.table = self.add_weight(shape=(self.v, self.d), initializer=ini, trainable=self.tr, name="table")

    def call(self, x):
        return tf.gather(self.table, x)


def build_model(vocab_size, mask=True, emb=32, filt=64, ks=(2, 3, 5)):
    inp = tf.keras.Input(shape=(MAXLEN,), dtype="int32", name="tokens")
    e = Lookup(vocab_size, emb, name="emb")(inp)
    if mask:  # 0 for PAD, 1 otherwise; a fixed lookup keeps the graph to GATHER/MUL (int8/TFLM friendly)
        table = np.ones((vocab_size, 1), dtype=np.float32)
        table[PAD] = 0
        m = Lookup(vocab_size, 1, init=table, trainable=False, name="pad_mask")(inp)
    feats = []
    for k in ks:
        c = tf.keras.layers.Conv1D(filt, k, padding="same", use_bias=False)(e)
        c = tf.keras.layers.BatchNormalization()(c)
        c = tf.keras.layers.ReLU()(c)
        if mask:
            c = tf.keras.layers.Multiply()([c, m])
        feats.append(tf.keras.layers.GlobalMaxPooling1D()(c))
        feats.append(tf.keras.layers.GlobalAveragePooling1D()(c))
    h = tf.keras.layers.Dropout(0.3)(tf.keras.layers.Concatenate()(feats))
    out = tf.keras.layers.Dense(len(LABELS), name="logits")(h)
    return tf.keras.Model(inp, out)


def word_dropout(x, rng, p=0.15):
    drop = (rng.random(x.shape) < p) & (x != PAD)
    return np.where(drop, UNK, x)


def random_insert(x, rng, vocab_size, p):
    """With prob p per sentence, insert one random known word at a random position."""
    x = x.copy()
    for i in np.nonzero(rng.random(len(x)) < p)[0]:
        n = int((x[i] != PAD).sum())
        if n >= MAXLEN:
            continue
        pos = rng.integers(0, n + 1)
        x[i, pos + 1:n + 1] = x[i, pos:n]
        x[i, pos] = rng.integers(2, vocab_size)
    return x


def perturb_unk(x, rng):
    x = x.copy()
    for i in range(len(x)):
        n = int((x[i] != PAD).sum())
        x[i, rng.integers(0, n)] = UNK
    return x


def train(texts, ys, seed, mask, ls, ins, epochs=25):
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    vocab = build_vocab(texts)
    V = len(vocab) + 2
    X = encode(texts, vocab)
    Y = tf.keras.utils.to_categorical(np.asarray(ys), len(LABELS))
    model = build_model(V, mask=mask)
    steps = epochs * ((len(X) + 63) // 64)
    model.compile(
        tf.keras.optimizers.AdamW(tf.keras.optimizers.schedules.CosineDecay(3e-3, steps), weight_decay=1e-2),
        tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=ls),
    )
    for _ in range(epochs):
        xb = word_dropout(X, rng)
        if ins:
            xb = random_insert(xb, rng, V, ins)
        model.fit(xb, Y, batch_size=64, epochs=1, shuffle=True, verbose=0)
    return model, vocab, X


def to_tflite(model, rep_X):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([rep_X[i:i + 1]] for i in range(min(300, len(rep_X))))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_output_type = tf.int8  # token ids stay int32 (GATHER indices); everything else int8
    return conv.convert()


def run_tflite(blob, X):
    it = tf.lite.Interpreter(model_content=blob, experimental_op_resolver_type=
                             tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = np.zeros((len(X), len(LABELS)), dtype=np.float32)
    for n in range(len(X)):
        it.set_tensor(i["index"], X[n:n + 1])
        it.invoke()
        q = it.get_tensor(o["index"])[0].astype(np.float32)
        s, z = o["quantization"]
        out[n] = (q - z) * s if s else q
    ops = sorted({d["op_name"] for d in it._get_ops_details()})
    return out, ops


def make_data(tr_df, seed):
    """Competition train + template augmentation + hand-written natural questions (work/intent_extra.csv, x3)."""
    import pandas as pd
    from intent_common import normalize
    aug, _ = augment(tr_df, seed=seed)
    ex = pd.read_csv(OUT.parent / "intent_extra.csv")
    et, ey = [normalize(t) for t in ex.text], [LABELS.index(i) for i in ex.intent]
    return (np.concatenate([tr_df.text.values, aug.text.values] + [et] * 3),
            np.concatenate([tr_df.y.values, aug.y.values] + [ey] * 3))


if __name__ == "__main__":
    tr, te = load()
    mode = sys.argv[1] if len(sys.argv) > 1 else "cv"
    if mode == "cv":
        folds = list(GroupKFold(5).split(tr, tr.y, tr.group))[:2]
        for name, cfg in CONFIGS.items():
            res = []
            for f, (tri, vai) in enumerate(folds):
                texts, ys = make_data(tr.iloc[tri], seed=f)
                model, vocab, X = train(texts, ys, seed=f, **cfg)
                Xv, yv = encode(tr.text.values[vai], vocab), tr.y.values[vai]
                rng = np.random.default_rng(100 + f)
                acc = lambda x: (model.predict(x, verbose=0).argmax(1) == yv).mean()
                res.append((acc(Xv), acc(perturb_unk(Xv, rng)), acc(random_insert(Xv, rng, len(vocab) + 2, 1.0))))
            r = np.mean(res, 0)
            print(f"{name:16s} clean {r[0]:.4f} | 1 word->UNK {r[1]:.4f} | +1 random word {r[2]:.4f}", flush=True)
    elif mode == "predict":
        vocab = json.loads((OUT / "vocab.json").read_text())
        probs, ops = run_tflite((OUT / "intent_textcnn_int8.tflite").read_bytes(), encode(te.text.values, vocab))
        te["pred"] = [LABELS[i] for i in probs.argmax(1)]
        te[["question_id", "question", "pred"]].to_csv(OUT / "intent_pred_tflite.csv", index=False)
        print("ops", ops)
        print("pred dist", te.pred.value_counts().to_dict())
    else:
        cfg = CONFIGS[sys.argv[2] if len(sys.argv) > 2 else FINAL]
        texts, ys = make_data(tr, seed=0)
        model, vocab, X = train(texts, ys, seed=0, **cfg)
        blob = to_tflite(model, X)
        (OUT / "intent_textcnn_int8.tflite").write_bytes(blob)
        (OUT / "vocab.json").write_text(json.dumps(vocab, indent=0))
        fp = model.predict(encode(te.text.values, vocab), verbose=0).argmax(1)
        probs, ops = run_tflite(blob, encode(te.text.values, vocab))
        te["pred"] = [LABELS[i] for i in probs.argmax(1)]
        te[["question_id", "question", "pred"]].to_csv(OUT / "intent_pred_tflite.csv", index=False)
        print(f"config {cfg} | params {model.count_params()} | tflite {len(blob)} bytes | vocab {len(vocab)}")
        print("ops", ops)
        print("int8 vs fp32 disagree on test:", int((fp != probs.argmax(1)).sum()))
        print("pred dist", te.pred.value_counts().to_dict())
