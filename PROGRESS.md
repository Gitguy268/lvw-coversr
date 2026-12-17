# LvW-CoverSR progress

## 2026-12-16 orientation (before the plan OK)

- HOUSE-RULES.md was not on disk at the start; the user pasted it mid-session. Work so far follows it except that the plan was not shown first; nothing has been trained.
- Modal: $30.26 spent this month, the amount at which the workspace was disabled on 2026-12-08, so no credit is left. Everything runs on the M4.
- Speed probe (onnxruntime-web 1.31.1, WebGPU, Playwright Chromium 160, M4, warm median of 10, 300→1200 px including readback, fp16, dynamic H/W):
  64×32 (= realesr-general-x4v3, 1.21M params) 167 ms; 64×16 92 ms; 64×12 75 ms; 64×10 64 ms; 48×16 78 ms.
  Chosen: 64×12 (473k params), initialised from the first 12 convs of the base. The base itself misses the 100 ms gate.
- Openverse metadata: 45 queries × (any, large) × up to 6 pages (anonymous limit 20 a page, 1000 requests a day); 3,569 records after the block list (album, cover, record, film, franchise names) and the ≥512 px filter. Providers: Flickr, Wikimedia, rawpixel, StockSnap, museums. Wikimedia answered 429 to 8 parallel downloads; now one at a time.
- Synthetic covers: synth.py, 3,000 training covers (1024 px, 133 fonts, 108,740 words) and 100 eval covers (1200 px, 39 held-out fonts, 12,218 held-out words). Fonts and words split by hash.
- Text gate baseline (data/eval_text, 100 covers, LR from degrade.py with a fixed seed per file; 186 of 253 text boxes are read exactly by tesseract 5.5.5 psm 7 on the 1200 px original and are scored):
  bicubic LPIPS 0.480, CER 9.24%; base realesr-general-x4v3 LPIPS 0.184, CER 6.27%.
- Training speed: full LPIPS-VGG loss 1.26 s a step (batch 16, 256 px), VGG16 relu3_3 fp16 0.60 s; machine shared with other jobs (load average ~40).

## 2026-12-16/17 data and frozen sets (plan approved 2026-12-16; ye-layers: option c, UPSCALE toggle)

- Second Openverse round: 30 more queries, large only. 10,772 records, 7,567 pictures on disk (Wikimedia
  slow: one to three at a time, 1920 px thumbnails; missing train-side Wikimedia files were not fetched).
- Filters: StockSnap dropped (photos); flatness (share of near-flat pixels) and palette (share of pixels in
  the top 32 colours). Neither alone keeps photos out; eval/dev need flat ≥ 0.25 and palette ≥ 0.65, train
  flat ≥ 0.15 and palette ≥ 0.6.
- Split by creator (sha256 of provider|creator mod 20): 0–4 eval, 5 dev, rest train. Eval/dev also need
  ≥ 1200 px on the short side and at most 2 pictures per creator; 64-bit dHash removes near-duplicates
  inside eval/dev and drops train pictures within 8 bits of any eval/dev picture (6 dropped).
- Every eval and dev picture was looked at: 163 ids in data/eval_reject.txt (photos of objects, people,
  signs, brand and club logos, a film poster, a band promo, near-copies). Final: eval_cc 100, dev_cc 32,
  train_cc 2,520 (+ 3,000 synthetic).
- Frozen LR inputs: degrade.py with a fixed seed per file name, 1200 → 300 px.

| Set | bicubic LPIPS | base (realesr-general-x4v3) LPIPS |
|---|---|---|
| eval_cc (100, frozen) | 0.516 | 0.228 |
| dev_cc (32) | 0.502 | 0.203 |
| eval_text (100 synthetic) | 0.480 (CER 9.24%) | 0.184 (CER 6.27%) |

Gate for the student: eval_cc LPIPS ≤ 0.238 (base + 0.01) and ≤ 0.416 (bicubic − 0.10); eval_text CER
< 6.27%; < 100 ms in Chromium WebGPU.
- lvw-decrackle's main run (40k steps, started ~23:00) has the GPU; training waits for it, by the user's
  instruction.

## 2026-12-17 training

- lvw-decrackle finished at 06:52 (its run stopped at step 14,000 and its PROGRESS has the final gate table), so training started.
- v1: 64×12 from the truncated base, L1 + VGG16 relu3_3 (weight 1), batch 16 at 192 px, Adam 2e-4 OneCycle, EMA 0.999, 20,000 steps planned. 0.28 s a step on MPS.
  The truncated base before training scores 1.073 LPIPS on dev_cc (useless without training).
  Step 5,000: dev_cc LPIPS 0.343 (base 0.203, bicubic 0.502). The base gets its texture from GAN training; L1 + VGG pulls toward a smooth average.
- train.py gained --distill (L1 to realesr-general-x4v3's output on the same degraded input), --l1 and --init, as the fallback if v1 stalls.
- v1 step 10,000: dev_cc LPIPS 0.268; worse than the base on 30 of 32 dev pictures. Stopped at 07:42 (the run.sh line now has --stop 10000 so a re-run matches).
- v2 (07:43): from v1 ema_10000, L1 to the base's output (weight 1) + L1 to HR 0.2 + VGG 0.1, lr 1e-4, 15,000 steps, 0.33 s a step.
- v2 final (step 15,000, 82 min, peak RSS 2.56 GB): dev_cc LPIPS 0.227, flat from 0.231 at 5k and 0.227 at 10k.
- WebGPU bench on an idle machine (fp16, 300→1200, warm median): 64×12 74 ms, 64×14 84 ms, 64×16 96 ms. 64×16 leaves too little margin.
- dev_text: 60 more synthetic covers (held-out fonts and words, seed 777), 117 of 145 boxes readable on the original.
  base CER 6.31% LPIPS 0.204; bicubic 6.93%; v2 7.27% LPIPS 0.226. Copying the base caps text at the base, so v3 weighs the HR picture more.
- v3 (09:20): v2 grown to 64×14 with two identity conv + PReLU(1) layers (scripts/grow.py; dev_cc 0.2268 before training, same as v2),
  distill 1 + HR L1 0.5 + VGG 0.1, lr 1e-4, 15,000 steps. One v3 run only; then the better of v2 and v3 on dev goes to the frozen sets once.
- v3 dev: step 5k LPIPS 0.2255 CER 6.54%; 10k 0.2246 / 8.61%; 15k 0.2245 / 7.76% (117 boxes, noisy; exact-read rate 82 to 84%, base 82%).
  v3 15k: 84 min, peak RSS 2.15 GB. Chosen (best dev LPIPS; v2 had 7.27% CER but 0.227 LPIPS).

## 2026-12-17 frozen eval (once, v3 ema_15000) and release

| | eval_cc LPIPS | eval_text LPIPS | CER | exact | WebGPU 300→1200 |
|---|---|---|---|---|---|
| bicubic | 0.516 | 0.480 | 9.24% | | |
| base realesr-general-x4v3 | 0.228 | 0.184 | 6.27% | 79.6% | 167 ms |
| v3 PyTorch | 0.249 | 0.200 | 5.22% | 83.9% | |
| fp16 ONNX | 0.249 | 0.200 | 5.93% | 82.8% | 83.0 / 83.2 / 83.3 ms (first call 114 to 120) |
| int8 ONNX | 0.255 | 0.245 | 6.84% | 81.2% | 498 / 523 ms |
| fp32 ONNX | | | | | 112 ms |

Gate: LPIPS vs bicubic pass; LPIPS vs base + 0.01 (0.238) FAIL by 0.011; CER pass (PyTorch and fp16); speed pass.
Export parity on a dev cover: fp32 120 dB, fp16 82 dB, int8 40 dB. Contact sheet: artifacts/contact-sheet.jpg (local only, CC BY pictures).
- Published 2026-12-17 10:40: HF Lucasgitguy-co/LvW-CoverSR (public, BSD-3 weights, revision e10a560, FAILED stated on the card),
  GitHub Gitguy268/lvw-coversr (public, MIT code, CI green; check_release on the HF download passes).
- vinyl-shelf PR #24 (branch cover-upscale): "Sharpen small covers" setting, off by default (the README promises no requests),
  model pinned to e10a560. Chromium: 200 → 800 px, first call 2.0 to 4.3 s with downloads, then 39 to 50 ms; off and no-WebGPU
  make 0 requests. CI quality/e2e fail on the 4 tags.ts tsc errors that are on main too.
- ye-layers PR #7 (branch upscale): UPSCALE toggle, model bundled. COLOR 0.7 to 0.9 s, DEPTH 2.3 to 3.2 s, AI LAYERS 5.2 s.
- Players: no PRs needed; they get the shelf's stored thumbnail, which is the upscaled one when the setting is on.
