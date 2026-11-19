"""Print unfused params and GFLOPs at 320x240 for model yamls."""
import sys, copy
import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops

for cfg in sys.argv[1:]:
    m = DetectionModel(cfg, verbose=False)
    n = sum(p.numel() for p in m.parameters())
    nb = sum(b.numel() for name, b in m.named_buffers() if "running" in name)
    try:
        import thop
        fl = thop.profile(copy.deepcopy(m).eval(), inputs=(torch.zeros(1, 3, 240, 320),), verbose=False)[0] * 2 / 1e9
    except Exception as e:
        fl = float("nan")
    mf = copy.deepcopy(m).fuse(verbose=False)
    nf = sum(p.numel() for p in mf.parameters())
    print(f"{cfg:32s} params {n:>8,} (fused {nf:>8,}) GFLOPs@320x240 {fl:.3f} stride {m.stride.tolist()}")
