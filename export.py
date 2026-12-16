"""Export a checkpoint to release/: safetensors, ONNX fp32, fp16 and int8 (static QDQ, calibrated on dev covers).
Checks every ONNX file against the PyTorch output.   python export.py runs/v1/ema_20000.pt"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.transformers.float16 import convert_float_to_float16
from safetensors.torch import save_file

from arch import SRVGGNetCompact
from evaluate import pngs, read

OUT = Path("release")
NAME = "lvw-coversr-x4"


class DevCovers(CalibrationDataReader):
    def __init__(self):
        self.files = iter(pngs("data/dev_cc/lr")[:32])

    def get_next(self):
        p = next(self.files, None)
        return None if p is None else {"input": read(p).transpose(2, 0, 1)[None]}


def psnr(a, b):
    return float(10 * np.log10(1 / max(np.mean((a - b) ** 2), 1e-12)))


def main(ckpt):
    OUT.mkdir(exist_ok=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    m = SRVGGNetCompact(*ck["shape"]).eval()
    m.load_state_dict(ck["model"])
    save_file(m.state_dict(), OUT / f"{NAME}.safetensors", metadata={"shape": str(list(ck["shape"])), "source": str(ckpt)})
    fp32 = OUT / f"{NAME}-fp32.onnx"
    torch.onnx.export(m, torch.rand(1, 3, 64, 64), fp32, input_names=["input"], output_names=["output"], opset_version=17,
                      dynamo=False, dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height4", 3: "width4"}})
    # fp16 weights and maths, float32 input and output so callers pass plain Float32Arrays
    onnx.save(convert_float_to_float16(onnx.load(fp32), keep_io_types=True), OUT / f"{NAME}-fp16.onnx")
    quantize_static(str(fp32), str(OUT / f"{NAME}-int8.onnx"), DevCovers(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    op_types_to_quantize=["Conv"])  # quantising the PReLU, upsample and residual add broke it (13 dB)
    x = read(pngs("data/dev_cc/lr")[-1]).transpose(2, 0, 1)[None]
    with torch.no_grad():
        ref = m(torch.from_numpy(x)).clamp(0, 1).numpy()
    for f in sorted(OUT.glob(f"{NAME}-*.onnx")):
        y = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0].clip(0, 1)
        print(f"{f.name}: {f.stat().st_size / 1e6:.2f} MB, max abs diff {np.abs(y - ref).max():.4f}, PSNR vs PyTorch {psnr(y, ref):.1f} dB")


if __name__ == "__main__":
    main(sys.argv[1])
