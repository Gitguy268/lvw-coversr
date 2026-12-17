# LvW-CoverSR

A 4× super-resolution model for album covers and other flat graphic art, small enough to run in the browser. It has 547,440 parameters, the fp16 ONNX file is 1.1 MB, and it turns a 300 px cover into 1200 px in 83 ms on WebGPU on a MacBook Air M4.

It is Real-ESRGAN's SRVGGNetCompact at 64 channels × 14 convolutions, started from realesr-general-x4v3 and trained on CC0 and CC BY posters, illustrations and typography plus synthetic covers, degraded the way small covers online look: JPEG blocks, noise, blur and over-sharpened text.

The gate failed. Text and speed pass, but on graphic art the model is 0.021 LPIPS behind realesr-general-x4v3, and the gate allowed 0.01.

| Gate | Needed | LvW-CoverSR | Result |
|---|---|---|---|
| LPIPS on 100 CC covers, against bicubic | at least 0.10 better than 0.516 | 0.249 | pass |
| LPIPS on 100 CC covers, against realesr-general-x4v3 | at most 0.228 + 0.01 | 0.249 | fail |
| OCR character error rate, 100 synthetic text covers | below bicubic 9.24% and base 6.27% | 5.22% (fp16 ONNX 5.93%) | pass |
| 300 → 1200 px, Chromium WebGPU, M4 | under 100 ms | 83 ms (fp16) | pass |

What this means in use: it is about as sharp as realesr-general-x4v3 on lines and text, a little softer on fine texture, and twice as fast, which is the difference between under and over 100 ms in a browser.

## Results

LPIPS is the AlexNet version (lower is better). Character error rate is tesseract 5.5.5 reading the text lines that it reads exactly on the 1200 px original (186 of 253). Inputs are 300 px, made from the 1200 px original by a fixed degradation per file.

| Model | Parameters | CC covers LPIPS | Text covers LPIPS | Text CER | Lines read exactly | WebGPU 300 → 1200 |
|---|---|---|---|---|---|---|
| bicubic | | 0.516 | 0.480 | 9.24% | | |
| realesr-general-x4v3 | 1,213,296 | 0.228 | 0.184 | 6.27% | 79.6% | 167 ms |
| LvW-CoverSR (PyTorch) | 547,440 | 0.249 | 0.200 | 5.22% | 83.9% | |
| LvW-CoverSR fp16 ONNX | | 0.249 | 0.200 | 5.93% | 82.8% | 83 ms |
| LvW-CoverSR int8 ONNX | | 0.255 | 0.245 | 6.84% | 81.2% | 498 ms |

The int8 file is slow on WebGPU, most likely because onnxruntime-web does not run its quantise and dequantise operators on the GPU; it is there for CPU use.

## Formats

| File | Size | For | Matches PyTorch |
|---|---|---|---|
| `lvw-coversr-x4.safetensors` | 2.2 MB | PyTorch, with `arch.py` | |
| `lvw-coversr-x4-fp32.onnx` | 2.2 MB | onnxruntime on CPU or GPU | 120 dB PSNR |
| `lvw-coversr-x4-fp16.onnx` | 1.1 MB | onnxruntime-web on WebGPU (the one to use in a browser) | 82 dB PSNR |
| `lvw-coversr-x4-int8.onnx` | 0.6 MB | onnxruntime on CPU | 40 dB PSNR |

All take `input`, float32 RGB in 0 to 1, shape `[1, 3, H, W]` with any H and W, and give `output` at `[1, 3, 4H, 4W]`. The fp16 file keeps float32 input and output. GGUF and MLX were not made: there is no llama.cpp image model runtime for this, and on a Mac the ONNX file already runs in any browser.

## Install

```bash
git clone https://github.com/Gitguy268/lvw-coversr && cd lvw-coversr
uv venv --python 3.13 .venv && source env.sh && uv pip install -r requirements.txt
hf download Lucasgitguy-co/LvW-CoverSR --local-dir release
```

Upscale a picture in Python:

```python
import numpy as np, onnxruntime as ort
from PIL import Image

s = ort.InferenceSession("release/lvw-coversr-x4-fp32.onnx")
x = np.asarray(Image.open("cover.jpg").convert("RGB"), np.float32).transpose(2, 0, 1)[None] / 255
y = s.run(None, {"input": x})[0][0].clip(0, 1).transpose(1, 2, 0)
Image.fromarray((y * 255 + 0.5).astype(np.uint8)).save("cover-4x.png")
```

In a browser, with onnxruntime-web:

```js
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs';
const s = await ort.InferenceSession.create(
  'https://huggingface.co/Lucasgitguy-co/LvW-CoverSR/resolve/main/lvw-coversr-x4-fp16.onnx',
  { executionProviders: ['webgpu'] });
const { output } = await s.run({ input: new ort.Tensor('float32', planarRgb, [1, 3, h, w]) });
```

Every step of making the model is a stage of `run.sh`: `setup`, `data`, `eval-base`, `train`, `dev`, `eval`, `export`, `bench`, `sheet` and `publish`.

<details>
<summary>Training data</summary>

No pictures are in this repository or in the model files. The manifests list every picture with its creator, licence and source page.

| Source | Licence | Pictures | Used for |
|---|---|---|---|
| Openverse: Wikimedia Commons, Flickr, rawpixel, museums | CC0 1.0 | 888 train, 15 dev, 48 eval | training, dev, frozen eval |
| Openverse: same providers | CC BY 1.0 to 4.0 | 1,632 train, 17 dev, 52 eval | training, dev, frozen eval |
| Synthetic covers from `synth.py` | MIT (this repo) | 3,000 train, 60 dev, 100 eval | training, text score |

- Openverse search: 75 queries for posters, illustration, typography, screen prints, flat design and similar. Album covers, record sleeves, film posters and franchise names were filtered out, and StockSnap was left out because it is photos.
- Pictures were kept when they are flat (a share of near-flat pixels) and have few colours (a share of pixels in their top 32 colours). Neither test alone keeps photos out.
- Split by creator, so no creator is in two splits. Eval and dev take at most 2 pictures per creator, need at least 1200 px, and I looked at every one of them and removed 163 (photos of objects, people, signs, brand logos, a film poster, a band promo, near copies). Training pictures within 8 bits of dHash of an eval or dev picture were dropped (6).
- Synthetic covers: flat colour blocks, gradients, halftone, grain and big type in 172 macOS fonts. 39 fonts and 10% of the words in `/usr/share/dict/words` are held out for the text sets. No font files are distributed.

</details>

<details>
<summary>How it was trained</summary>

- Degradation (`degrade.py`): Real-ESRGAN's two stages rebuilt in OpenCV. Blur (Gaussian and generalised Gaussian), resize, Gaussian and Poisson noise, JPEG at quality 30 to 95 skewed towards the low end, then a second round ending in an unsharp mask (35% of the time) and JPEG at 30 to 90.
- Crops: 192 px, 8 per CC picture and 6 per synthetic cover, 60% of those centred on a line of text; 38,128 crops.
- Speed first: I measured SRVGGNetCompact sizes in Chromium WebGPU before training. 64×32 (realesr-general-x4v3) takes 167 ms, 64×16 96 ms, 64×14 84 ms, 64×12 74 ms.
- v1: 64×12, the first 12 convolutions of realesr-general-x4v3, L1 plus VGG16 relu3_3 loss. Dev LPIPS 0.343 at 5,000 steps and 0.268 at 10,000 (base 0.203); stopped. A plain loss pulls towards a smooth average, and the base gets its crispness from GAN training.
- v2: from v1, L1 to realesr-general-x4v3's own output on the same input (weight 1) plus a little L1 (0.2) and VGG (0.1) to the original. 15,000 steps, dev LPIPS 0.227. Copying the base made text slightly worse than the base on a 60-cover dev text set (CER 7.27% against 6.31%).
- v3, released: v2 grown to 64×14 by adding two identity layers (same output as v2 before training), then the same loss with the weight on the original raised to 0.5 for text. 15,000 steps, dev LPIPS 0.224.
- Batch 16, Adam at 1e-4 with a one-cycle cosine schedule, EMA 0.999, fp16 VGG on MPS. All on a MacBook Air M4 with 16 GB: 48 + 82 + 84 minutes; v2 and v3 peaked at 2.6 and 2.1 GB of memory.
- The frozen eval sets were scored once, on the final v3 checkpoint, after it was chosen on dev.

</details>

## Tested

| What | Result |
|---|---|
| Frozen 100 CC covers and 100 synthetic text covers | numbers above |
| ONNX files against PyTorch on a dev cover | fp32 120 dB, fp16 82 dB, int8 40 dB PSNR |
| `scripts/check_release.py` on the files downloaded from Hugging Face | passes |
| Chromium 160 WebGPU, 300 → 1200 px, three runs | fp16 83.0, 83.2, 83.3 ms; first call 114 to 120 ms |
| Contact sheet of 20 comparisons (input, bicubic, base, this model, original) | looked at; kept locally because it shows CC BY pictures |
| [vinyl-shelf #24](https://github.com/Gitguy268/vinyl-shelf/pull/24), Chromium WebGPU, model from Hugging Face | 200 px cover to 800 px; first call 2.0 to 4.3 s with downloads, then 39 to 50 ms |
| [YE LAYERS #7](https://github.com/Gitguy268/ye-layers/pull/7), Chromium WebGPU, synthetic cover | 300 to 1200 px, then COLOR in 0.7 to 0.9 s, DEPTH 2.3 to 3.2 s, AI LAYERS 5.2 s |

## Not tested

| What | Why |
|---|---|
| Real album covers | none are used or kept, by design |
| Safari and Firefox WebGPU | only Chromium was run |
| Other GPUs than the M4 | none available |
| Photos | the model is tuned for flat graphic art and is likely worse than realesr-general-x4v3 on photos |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security problems: [SECURITY.md](SECURITY.md).

## Licence

The code is MIT ([LICENSE](https://github.com/Gitguy268/lvw-coversr/blob/main/LICENSE)). The model weights start from and were distilled from Real-ESRGAN's realesr-general-x4v3, so they are under BSD-3-Clause, Copyright (c) 2021 Xintao Wang ([LICENSE](https://huggingface.co/Lucasgitguy-co/LvW-CoverSR/blob/main/LICENSE) on Hugging Face, and in [NOTICE](NOTICE)). The training pictures keep their own CC0 and CC BY licences and are not distributed.
