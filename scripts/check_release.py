"""The released ONNX files give the output the released safetensors give in PyTorch.
python scripts/check_release.py release"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arch import SRVGGNetCompact  # noqa: E402

d = Path(sys.argv[1])
sd = load_file(d / "lvw-coversr-x4.safetensors")
convs = sum(1 for k in sd if k.startswith("body.") and k.endswith(".weight") and sd[k].dim() == 4) - 2
m = SRVGGNetCompact(sd["body.0.weight"].shape[0], convs).eval()
m.load_state_dict(sd)
# flat-art test pattern: colour blocks, a gradient, a disc and a little noise (pure noise is unfair to int8)
yy, xx = np.mgrid[0:48, 0:40] / 48.0
x = np.stack([(xx > 0.4) * 0.8 + 0.1, yy * 0.9, ((xx - 0.4) ** 2 + (yy - 0.5) ** 2 < 0.06) * 0.7 + 0.2])
x = (x + np.random.default_rng(0).normal(0, 0.02, x.shape)).clip(0, 1).astype(np.float32)[None]
with torch.no_grad():
    ref = m(torch.from_numpy(x)).clamp(0, 1).numpy()
# fp16 maths and int8 quantisation cost precision; these floors sit well under what export.py measured
floors = {"fp32": 60, "fp16": 40, "int8": 25}
for kind, floor in floors.items():
    y = ort.InferenceSession(str(d / f"lvw-coversr-x4-{kind}.onnx")).run(None, {"input": x})[0].clip(0, 1)
    psnr = 10 * np.log10(1 / max(float(np.mean((y - ref) ** 2)), 1e-12))
    print(f"{kind}: {psnr:.1f} dB")
    assert y.shape == (1, 3, 192, 160) and psnr >= floor, kind
