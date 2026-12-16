"""20 side-by-side crops: input (300 px, shown 4× nearest), bicubic, realesr-general-x4v3, LvW-CoverSR, original.
python contact_sheet.py CKPT  ->  artifacts/contact-sheet.jpg (local only: the CC pictures are not committed)"""
import json, sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from evaluate import pngs, read, upscaler

TILE, CROP = 300, 300


def busiest(img):
    g = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    e = cv2.boxFilter(np.abs(cv2.Laplacian(g, cv2.CV_32F)), -1, (CROP, CROP), normalize=True)
    y, x = np.unravel_index(np.argmax(e[CROP // 2:-CROP // 2, CROP // 2:-CROP // 2]), e[CROP // 2:-CROP // 2, CROP // 2:-CROP // 2].shape)
    return x, y


def main(ckpt):
    ups = [upscaler("bicubic"), upscaler("base"), upscaler(ckpt)]
    rows = [("eval_cc", p) for p in pngs("data/eval_cc/lr")[::7][:14]] + [("eval_text", p) for p in pngs("data/eval_text/lr")[:6]]
    boxes = json.loads(Path("data/eval_text/boxes.json").read_text())
    heads = ["input (nearest)", "bicubic", "realesr-general-x4v3", "LvW-CoverSR", "original"]
    sheet = Image.new("RGB", (TILE * 5, 30 + TILE * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
    for i, h in enumerate(heads):
        d.text((i * TILE + 8, 6), h, fill="black", font=font)
    for r, (s, p) in enumerate(rows):
        lr, hr = read(p), read(Path("data") / s / "hr" / p.name)
        x = torch.from_numpy(lr).permute(2, 0, 1)[None]
        with torch.no_grad():
            outs = [u(x).float().cpu()[0].permute(1, 2, 0).numpy() for u in ups]
        if s == "eval_text" and boxes[p.name]:
            x0, y0, x1, y1, _ = boxes[p.name][-1]  # the smallest line is the hardest
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        else:
            cx, cy = busiest(hr)
            cx, cy = cx + CROP // 2, cy + CROP // 2
        cx, cy = int(np.clip(cx - CROP // 2, 0, 1200 - CROP)), int(np.clip(cy - CROP // 2, 0, 1200 - CROP))
        near = np.repeat(np.repeat(lr, 4, 0), 4, 1)
        for c, img in enumerate([near, *outs, hr]):
            tile = (np.clip(img[cy:cy + CROP, cx:cx + CROP], 0, 1) * 255).astype(np.uint8)
            sheet.paste(Image.fromarray(tile).resize((TILE, TILE), Image.NEAREST), (c * TILE, 30 + r * TILE))
    Path("artifacts").mkdir(exist_ok=True)
    sheet.save("artifacts/contact-sheet.jpg", quality=92)
    print("artifacts/contact-sheet.jpg", sheet.size)


if __name__ == "__main__":
    main(sys.argv[1])
