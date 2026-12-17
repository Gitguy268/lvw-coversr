"""Synthetic covers: flat colour blocks, big type in many fonts, halftone, gradients, grain.

  python synth.py train N OUT   # N training covers (1024 px) from the train fonts and words
  python synth.py eval N OUT    # N eval covers (1200 px) from held-out fonts and words, with text boxes in boxes.json
"""
import hashlib, json, math, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts", str(Path.home() / "Library/Fonts")]
SKIP_FONTS = ("webdings", "wingdings", "symbol", "zapf", "dingbat", "emoji", "lastresort", "keyboard", "braille", "bodoni ornaments")


def _bucket(s, n):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16) % n


def latin_fonts():
    out = []
    for d in FONT_DIRS:
        for f in sorted(Path(d).glob("*")):
            if f.suffix.lower() not in (".ttf", ".otf", ".ttc") or any(k in f.name.lower() for k in SKIP_FONTS):
                continue
            try:
                font = ImageFont.truetype(str(f), 40)
                masks = [bytes(font.getmask(c)) for c in "AaBbOo"]
                tofu = bytes(font.getmask("￿"))
                if len(set(masks)) == 6 and tofu not in masks:  # real, distinct Latin glyphs
                    out.append(str(f))
            except Exception:
                pass
    return out


def split(items, held_out):
    return [x for x in items if (_bucket(Path(x).name if "/" in x else x, 5) == 0) == held_out]


def words(held_out):
    ws = [w.strip() for w in open("/usr/share/dict/words") if 3 <= len(w.strip()) <= 9 and w.strip().isalpha()]
    return [w for w in ws if (_bucket(w, 10) == 0) == held_out]


def _palette(rng):
    base = rng.uniform(0, 360)
    cols = []
    for i in range(int(rng.integers(3, 6))):
        h = (base + rng.choice([0, 30, 120, 180, 210, 300]) + rng.normal(0, 10)) % 360
        s, v = rng.uniform(0.2, 1), rng.uniform(0.15, 1)
        c = v * s
        x = c * (1 - abs((h / 60) % 2 - 1))
        r, g, b = [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)][int(h // 60) % 6]
        cols.append(tuple(int(255 * (t + v - c)) for t in (r, g, b)))
    if rng.random() < 0.5:
        cols.append((245, 240, 230) if rng.random() < 0.5 else (20, 20, 20))
    return cols


def _lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def _halftone(draw, rng, box, color, S):
    x0, y0, x1, y1 = box
    step = int(rng.integers(6, 22)) * S
    ang = rng.uniform(0, math.pi / 4)
    ca, sa = math.cos(ang), math.sin(ang)
    for gy in range(y0 - step, y1 + step, step):
        for gx in range(x0 - step, x1 + step, step):
            x = x0 + (gx - x0) * ca - (gy - y0) * sa
            y = y0 + (gx - x0) * sa + (gy - y0) * ca
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            r = step * 0.55 * ((x - x0) / max(1, x1 - x0) * 0.8 + 0.2)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=color)


def cover(rng, size, fonts, vocab, S=2):
    """Returns (PIL RGB image of size×size, [text boxes as (x0, y0, x1, y1, text)])."""
    W = size * S
    pal = _palette(rng)
    bg = pal[0]
    im = Image.new("RGB", (W, W), bg)
    if rng.random() < 0.4:  # gradient background
        a, b = np.array(pal[0], np.float32), np.array(pal[1], np.float32)
        t = np.linspace(0, 1, W, dtype=np.float32)
        grad = t[:, None] if rng.random() < 0.5 else (np.hypot(*np.meshgrid(t - 0.5, t - 0.5)) * 1.4)
        grad = np.broadcast_to(grad[..., None] if grad.ndim == 2 else grad[:, :, None], (W, W, 1))
        im = Image.fromarray((a + (b - a) * np.clip(grad, 0, 1)).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(int(rng.integers(1, 7))):
        c = pal[int(rng.integers(1, len(pal)))]
        x0, y0 = rng.integers(-W // 4, W, 2)
        w, h = rng.integers(W // 10, W // 1.5, 2)
        kind = rng.choice(["rect", "circle", "tri", "stripes", "halftone", "ring"])
        if kind == "rect":
            d.rectangle([x0, y0, x0 + w, y0 + h], fill=c)
        elif kind == "circle":
            d.ellipse([x0, y0, x0 + w, y0 + w], fill=c)
        elif kind == "ring":
            d.ellipse([x0, y0, x0 + w, y0 + w], outline=c, width=int(rng.integers(4, 40)) * S)
        elif kind == "tri":
            d.polygon([tuple(p) for p in rng.integers(-W // 4, W + W // 4, (3, 2))], fill=c)
        elif kind == "stripes":
            sw = int(rng.integers(6, 60)) * S
            for k in range(0, h, sw * 2):
                d.rectangle([x0, y0 + k, x0 + w, y0 + k + sw], fill=c)
        else:
            _halftone(d, rng, (int(x0), int(y0), int(x0 + w), int(y0 + h)), c, S)
    boxes = []
    n_lines = int(rng.integers(1, 5))
    y = int(rng.uniform(0.04, 0.3) * W)
    for i in range(n_lines):
        hpx = int((rng.uniform(80, 240) if i == 0 else rng.uniform(36, 100)) * S)  # cap height-ish, HR px
        text = " ".join(rng.choice(vocab) for _ in range(int(rng.integers(1, 4))))
        text = text.upper() if rng.random() < 0.6 else text.title() if rng.random() < 0.5 else text
        font = ImageFont.truetype(fonts[int(rng.integers(len(fonts)))], hpx)
        x0b, y0b, x1b, y1b = d.textbbox((0, 0), text, font=font)
        while x1b - x0b > W * 0.92 and hpx > 30 * S:
            hpx = int(hpx * 0.85)
            font = ImageFont.truetype(font.path, hpx)
            x0b, y0b, x1b, y1b = d.textbbox((0, 0), text, font=font)
        if x1b - x0b > W * 0.92 or y + (y1b - y0b) > W * 0.97:
            continue
        x = int(rng.uniform(0.04 * W, W * 0.96 - (x1b - x0b)))
        region = np.asarray(im.crop((x, y, x + x1b - x0b, y + y1b - y0b)).resize((8, 8)))
        local = region.reshape(-1, 3).mean(0)
        col = max(pal + [(255, 255, 255), (0, 0, 0)], key=lambda c: abs(_lum(c) - _lum(local)))
        d.text((x - x0b, y - y0b), text, font=font, fill=col)
        boxes.append((x // S, y // S, (x + x1b - x0b) // S + 1, (y + y1b - y0b) // S + 1, text))
        y += (y1b - y0b) + int(rng.uniform(0.02, 0.12) * W)
    im = im.resize((size, size), Image.LANCZOS)
    if rng.random() < 0.4:  # print grain
        a = np.asarray(im).astype(np.float32) + rng.normal(0, rng.uniform(2, 8), (size, size, 1))
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return im, boxes


def main(mode, n, out, seed=None):
    held = mode == "eval"
    fonts, vocab = split(latin_fonts(), held), words(held)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed) if seed else 1234 if held else 99)
    meta = {}
    for i in range(int(n)):
        im, boxes = cover(rng, 1200 if held else 1024, fonts, vocab)
        im.save(out / f"synth_{i:05d}.png")
        meta[f"synth_{i:05d}.png"] = boxes
    (out / "boxes.json").write_text(json.dumps(meta))
    print(len(fonts), "fonts", len(vocab), "words", n, "covers ->", out)


if __name__ == "__main__":
    if len(sys.argv) == 1:  # self-check: held-out fonts and words don't overlap the training ones
        f = latin_fonts()
        assert not set(split(f, True)) & set(split(f, False)) and split(f, True)
        assert not set(words(True)) & set(words(False))
        im, b = cover(np.random.default_rng(0), 256, split(f, False), words(False))
        assert im.size == (256, 256)
        print("ok", len(f), "fonts")
    else:
        main(*sys.argv[1:])
