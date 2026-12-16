"""Split raw/sources.jsonl by creator into train / dev / eval and write the 1200 px eval originals.

  python build_dataset.py flatness   # score every image (raw/flatness.json)
  python build_dataset.py build      # data/train_cc, data/dev_cc/hr, data/eval_cc/hr + manifests

Split by creator, so one designer's work never lands on both sides. The eval set is frozen: the
manifest (URL, licence, creator, sha256) is committed, the pictures are not.
"""
import hashlib, json, sys
from pathlib import Path

import cv2
import numpy as np

RAW = Path("raw")
EVAL_N, DEV_N = 100, 50
# Thresholds on (flatness, palette); neither alone keeps photos out, and the eval picks were also checked by eye.
EVAL_MIN, TRAIN_MIN = (0.25, 0.65), (0.15, 0.6)
REJECT = Path("data/eval_reject.txt")  # ids looked at and dropped from eval/dev: photos, scans of objects, near-duplicates


def pngs(d):
    return sorted(p for p in Path(d).glob("*.png") if not p.name.startswith("._"))


def sources():
    return [json.loads(l) for l in (RAW / "sources.jsonl").read_text().splitlines()]


def load(r):
    return cv2.imread(str(RAW / "img" / r["file"]), cv2.IMREAD_COLOR)


def flatness(img):
    h, w = img.shape[:2]
    f = 512 / max(h, w)
    g = cv2.cvtColor(cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g.astype(np.float32) / 255, (3, 3), 0)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return float((mag < 0.02).mean())


def palette(img):
    """Share of pixels in the 32 most common colours (4 bits a channel). Flat art is high, photos low."""
    h, w = img.shape[:2]
    f = 256 / max(h, w)
    q = (cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) >> 4).astype(np.int32)
    counts = np.bincount((q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]).ravel(), minlength=4096)
    return float(np.sort(counts)[-32:].sum() / counts.sum())


def dhash(img):
    """64-bit difference hash of the centre square: near-duplicates (re-uploads, other sizes) differ by a few bits."""
    g = cv2.cvtColor(square(img, 256), cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).ravel()), 2)


def near(h, hashes, bits=8):
    return any(bin(h ^ o).count("1") <= bits for o in hashes)


def split_of(r):
    who = f"{r.get('provider')}|{r.get('creator') or r.get('creator_url') or r['id']}".lower()
    b = int(hashlib.sha256(who.encode()).hexdigest(), 16) % 20
    # eval gets a quarter of the creators: pictures of 1200 px and up that are flat art are scarce
    return "eval" if b < 5 else "dev" if b == 5 else "train"


def square(img, size):
    h, w = img.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_AREA)


def cmd_flatness():
    out = {}
    for r in sources():
        img = load(r)
        if img is not None:
            out[r["id"]] = {"flat": flatness(img), "pal": palette(img), "dhash": dhash(img)}
    (RAW / "flatness.json").write_text(json.dumps(out))
    for k in ("flat", "pal"):
        v = np.array([o[k] for o in out.values()])
        print(len(v), k, "quantiles", np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3))


def pick(rows, n):
    """At most two pictures per creator, in a fixed order, so the set is diverse and reproducible."""
    seen, out = {}, []
    for r in sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest()):
        who = (r.get("creator") or r["id"]).lower()
        if seen.get(who, 0) < 2:
            seen[who] = seen.get(who, 0) + 1
            out.append(r)
        if len(out) == n:
            break
    return out


def cmd_review(name="eval"):
    """Numbered grids of the eval (or dev) candidates for a look by eye; put rejected ids in data/eval_reject.txt."""
    flat = json.loads((RAW / "flatness.json").read_text())
    reject = set(REJECT.read_text().split()) if REJECT.exists() else set()
    rows = [r for r in sources() if r["id"] in flat and r.get("provider") != "stocksnap" and split_of(r) == name
            and min(r["width"], r["height"]) >= 1200 and flat[r["id"]]["flat"] >= EVAL_MIN[0]
            and flat[r["id"]]["pal"] >= EVAL_MIN[1] and r["id"] not in reject]
    rows = pick(rows, 10**6)
    out = Path("artifacts/review")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps([r["id"] for r in rows]))
    for g in range(0, len(rows), 24):
        tiles = []
        for i, r in enumerate(rows[g:g + 24], g):
            t = cv2.resize(square(load(r), 600), (200, 200), interpolation=cv2.INTER_AREA)
            cv2.putText(t, str(i), (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            tiles.append(t)
        tiles += [np.zeros_like(tiles[0])] * (24 - len(tiles))
        cv2.imwrite(str(out / f"{name}_{g // 24}.jpg"), np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, 24, 6)]))
    print(len(rows), "candidates ->", out)


def cmd_build():
    flat = json.loads((RAW / "flatness.json").read_text())
    rows = [r for r in sources() if r["id"] in flat]
    rows = [r for r in rows if r.get("provider") != "stocksnap"]  # stock photography only
    reject = set(REJECT.read_text().split()) if REJECT.exists() else set()
    ok = lambda r, mins: flat[r["id"]]["flat"] >= mins[0] and flat[r["id"]]["pal"] >= mins[1]
    by = {s: [r for r in rows if split_of(r) == s] for s in ("train", "dev", "eval")}
    held = []  # hashes of every eval and dev picture
    for name, n in (("eval", EVAL_N), ("dev", DEV_N)):
        cand = [r for r in by[name] if min(r["width"], r["height"]) >= 1200 and ok(r, EVAL_MIN) and r["id"] not in reject]
        chosen = []
        for r in pick(cand, 10**6):
            if len(chosen) < n and not near(flat[r["id"]]["dhash"], held):
                chosen.append(r)
                held.append(flat[r["id"]]["dhash"])
        d = Path(f"data/{name}_cc")
        (d / "hr").mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(chosen):
            cv2.imwrite(str(d / "hr" / f"cc_{i:03d}.png"), square(load(r), 1200))
        keys = ("id", "title", "creator", "creator_url", "license", "license_version", "license_url", "url",
                "foreign_landing_url", "provider", "sha256")
        (d / "manifest.jsonl").write_text("".join(json.dumps({"file": f"cc_{i:03d}.png", **{k: r.get(k) for k in keys}}) + "\n"
                                                  for i, r in enumerate(chosen)))
        print(name, len(cand), "candidates,", len(chosen), "chosen")
    d = Path("data/train_cc")
    d.mkdir(parents=True, exist_ok=True)
    train = [r for r in by["train"] if ok(r, TRAIN_MIN)]
    dups = [r for r in train if near(flat[r["id"]]["dhash"], held)]
    train = [r for r in train if r not in dups]
    print("train: dropped", len(dups), "near-duplicates of eval/dev pictures")
    for r in train:
        img = load(r)
        h, w = img.shape[:2]
        f = min(1.0, 1280 / max(h, w))  # downscaling also cleans the source's own JPEG noise
        if f < 1:
            img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        if min(img.shape[:2]) >= 256:
            cv2.imwrite(str(d / f"{r['id']}.png"), img)
    (d / "manifest.jsonl").write_text("".join(json.dumps({k: r.get(k) for k in ("id", "creator", "license", "url", "foreign_landing_url")}) + "\n" for r in train))
    print("train", len(train), "of", len(by["train"]))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        a = np.zeros((600, 800, 3), np.uint8)
        assert flatness(a) == 1.0 and square(a, 300).shape == (300, 300, 3)
        b = np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8)
        assert near(dhash(b), [dhash(cv2.resize(b, (400, 300)))]) and not near(dhash(b), [dhash(255 - b)])
        assert split_of({"id": "x", "creator": "A", "provider": "p"}) == split_of({"id": "y", "creator": "a", "provider": "p"})
        print("ok")
    else:
        {"flatness": cmd_flatness, "build": cmd_build, "review": cmd_review}[sys.argv[1]](*sys.argv[2:])
