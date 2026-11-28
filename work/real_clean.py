"""Clean pseudo labels: per-class thresholds, drop book boxes covering phones, cross-class NMS."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent
TH = {0: 0.35, 1: 0.35, 2: 0.4, 3: 0.3, 4: 0.35, 5: 0.15}

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0

def inter_frac(a, b):  # intersection / area of a
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    ar = (a[2]-a[0])*(a[3]-a[1])
    return ix * iy / ar if ar > 0 else 0

d = json.loads((R / "real_pseudo.json").read_text())
out = {}
for k, v in d.items():
    v = [x for x in v if x[1] >= TH[x[0]]]
    v.sort(key=lambda x: -x[1])
    keep = []
    for x in v:
        ok = True
        for y in keep:
            if x[0] == y[0] and iou(x[2:], y[2:]) > 0.5: ok = False
            if x[0] != y[0] and iou(x[2:], y[2:]) > 0.6 and x[1] < y[1]: ok = False
            if x[0] == 3 and y[0] == 2 and inter_frac(x[2:], y[2:]) > 0.5 and (y[4]-y[2])*(y[5]-y[3]) < 0.5*(x[4]-x[2])*(x[5]-x[3]) + 1 and inter_frac(y[2:], x[2:]) > 0.8: ok = False
        if ok: keep.append(x)
    out[k] = keep
(R / "real_clean.json").write_text(json.dumps(out))
import collections; c = collections.Counter(x[0] for v in out.values() for x in v); print(dict(c))
