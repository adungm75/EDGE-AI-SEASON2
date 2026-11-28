import sys
from pathlib import Path
from PIL import Image, ImageDraw
R = Path(__file__).resolve().parent
ids = [int(x) for x in sys.argv[2].split(",")]
out = sys.argv[1]
W, H, C = 320, 240, 4
sheet = Image.new("RGB", (W * C, H * ((len(ids) + C - 1) // C)))
for i, n in enumerate(ids):
    im = Image.open(R / "real" / f"r{n:04d}.jpg").convert("RGB").resize((W, H)); dr = ImageDraw.Draw(im, "RGBA")
    for t in range(1, 10):
        c = (255, 0, 0, 90) if t == 5 else (255, 255, 0, 55)
        dr.line([t * W / 10, 0, t * W / 10, H], fill=c); dr.line([0, t * H / 10, W, t * H / 10], fill=c)
        dr.text((t * W / 10 + 1, 1), str(t), fill="white"); dr.text((1, t * H / 10), str(t), fill="white")
    dr.text((W - 34, H - 12), f"#{n}", fill=(255, 0, 255))
    sheet.paste(im, ((i % C) * W, (i // C) * H))
sheet.save(out)
