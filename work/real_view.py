import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
R = Path(__file__).resolve().parent
NAMES = "bottle cup phone book mouse box toy_car".split()
COL = ["cyan", "yellow", "lime", "red", "orange", "magenta", "white"]
src, out, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = json.loads((R / src).read_text())
keys = sorted(d)[a:b]
W, H, C = 256, 192, 5
sheet = Image.new("RGB", (W * C, H * ((len(keys) + C - 1) // C)))
for i, k in enumerate(keys):
    im = Image.open(R / "real" / k).convert("RGB").resize((W, H))
    dr = ImageDraw.Draw(im)
    dr.text((2, 2), k[1:5], fill="white")
    for c, s, x1, y1, x2, y2 in [z for z in d[k] if len(sys.argv) < 6 or z[0] == int(sys.argv[5])]:
        dr.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=COL[c], width=2)
        dr.text((x1 * W + 2, y1 * H + 1), f"{NAMES[c]}{s:.2f}"[:9], fill=COL[c])
    sheet.paste(im, ((i % C) * W, (i // C) * H))
sheet.save(out)
