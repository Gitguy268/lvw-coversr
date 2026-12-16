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
