"""Frozen-set evaluation: LPIPS (AlexNet) against the 1200 px original, and OCR character error rate on text boxes.

  python evaluate.py prep data/eval_cc            # hr/*.png -> lr/*.png (300 px), fixed seed per file, run once
  python evaluate.py score data/eval_cc MODEL     # MODEL: bicubic | base | path/to/ckpt.pt | path/to/model.onnx
Results go to results/<set>/<model>.json.
"""
import hashlib, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from degrade import degrade

DEV = os.environ.get("COVERSR_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")


def read(p):
    return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def write(p, rgb):
    cv2.imwrite(str(p), cv2.cvtColor((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))


def pngs(d):
    return sorted(p for p in Path(d).glob("*.png") if not p.name.startswith("._"))  # skip exFAT AppleDouble files


def prep(d):
    d = Path(d)
    (d / "lr").mkdir(exist_ok=True)
    for p in pngs(d / "hr"):
        rng = np.random.default_rng(int(hashlib.sha256(p.name.encode()).hexdigest()[:8], 16))
        write(d / "lr" / p.name, degrade(read(p), rng))


def upscaler(name):
    if name == "bicubic":
        return lambda x: F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)
    if name.endswith(".onnx"):
        import onnxruntime as ort
        s = ort.InferenceSession(name, providers=["CPUExecutionProvider"])
        return lambda x: torch.from_numpy(s.run(None, {"input": x.cpu().numpy()})[0]).float().clamp(0, 1)
    from arch import SRVGGNetCompact, load_base
    if name == "base":
        m = load_base()
    else:
        ck = torch.load(name, map_location="cpu", weights_only=True)
        m = SRVGGNetCompact(*ck["shape"])
        m.load_state_dict(ck["model"])
    m = m.eval().to(DEV)
    return lambda x: m(x.to(DEV)).clamp(0, 1)


def cer(ref, hyp):
    a, b = ref, " ".join(hyp.split())
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / max(1, len(a))


def ocr(crop):
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        write(f.name, crop)
        r = subprocess.run(["tesseract", f.name, "-", "--psm", "7", "-l", "eng"], capture_output=True, text=True)
    return r.stdout.strip()


def crops(img, boxes, pad=10):
    h, w = img.shape[:2]
    return [img[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)] for x0, y0, x1, y1, _ in boxes]


def score(d, name):
    import lpips
    d = Path(d)
    net = lpips.LPIPS(net="alex", verbose=False).to(DEV)
    up = upscaler(name)
    boxes = json.loads((d / "boxes.json").read_text()) if (d / "boxes.json").exists() else None
    readable = json.loads((d / "readable.json").read_text()) if (d / "readable.json").exists() else None
    per, ocr_jobs = {}, []
    with torch.no_grad():
        for p in pngs(d / "lr"):
            x = torch.from_numpy(read(p)).permute(2, 0, 1)[None]
            y = up(x).float().cpu()
            hr = torch.from_numpy(read(d / "hr" / p.name)).permute(2, 0, 1)[None]
            per[p.name] = {"lpips": net(y.to(DEV) * 2 - 1, hr.to(DEV) * 2 - 1).item()}
            if boxes:
                out = y[0].permute(1, 2, 0).numpy()
                keep = [b for i, b in enumerate(boxes[p.name]) if readable is None or i in readable[p.name]]
                ocr_jobs += [(p.name, b[4], c) for b, c in zip(keep, crops(out, keep))]
    res = {"model": name, "set": d.name, "n": len(per), "lpips": float(np.mean([v["lpips"] for v in per.values()]))}
    if ocr_jobs:
        with ThreadPoolExecutor(8) as ex:
            hyps = list(ex.map(lambda j: ocr(j[2]), ocr_jobs))
        errs = [cer(t, h) for (_, t, _), h in zip(ocr_jobs, hyps)]
        res |= {"cer": float(np.mean(errs)), "boxes": len(errs), "exact": float(np.mean([e == 0 for e in errs]))}
        res["ocr"] = [{"file": f, "text": t, "read": h} for (f, t, _), h in zip(ocr_jobs, hyps)]
    res["per_image"] = per
    tag = Path(name).stem if Path(name).parent.name in ("", "release") else f"{Path(name).parent.name}_{Path(name).stem}"
    out = Path("results") / d.name / (tag + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_image", "ocr")}))
    return res


def readable(d):
    """Keep the text boxes tesseract reads exactly on the 1200 px original, so the OCR score measures upscaling damage."""
    d = Path(d)
    boxes = json.loads((d / "boxes.json").read_text())
    keep, total = {}, 0
    for name, bs in boxes.items():
        hr = read(d / "hr" / name)
        hyps = [ocr(c) for c in crops(hr, bs)]
        keep[name] = [i for i, (b, h) in enumerate(zip(bs, hyps)) if cer(b[4], h) == 0]
        total += len(bs)
    (d / "readable.json").write_text(json.dumps(keep))
    print(sum(map(len, keep.values())), "of", total, "boxes read exactly on the original")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        assert cer("abc", "abc") == 0 and cer("abc", "abd") == 1 / 3 and cer("ab", "") == 1 and cer("a b", " a  b ") == 0
        print("ok")
    else:
        {"prep": prep, "score": score, "readable": readable}[sys.argv[1]](*sys.argv[2:])
