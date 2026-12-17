"""Fine-tune a 12-conv SRVGGNetCompact, initialised from the first 12 convs of realesr-general-x4v3.

  python train.py --steps 40000 --out runs/v1
Loss: L1 + VGG16 relu3_3 feature L1 against the clean original (the gate scores with LPIPS-AlexNet, a different
network). Full LPIPS-VGG cost 1.2 s a step on the M4; this costs about a third of that.
"""
import argparse, json, random, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from arch import SRVGGNetCompact, load_base
from degrade import degrade

HR = 192


def student_from_base(num_conv=12):
    base = load_base()
    m = SRVGGNetCompact(64, num_conv)
    keep = 2 + 2 * num_conv  # first conv + PReLU, then num_conv conv + PReLU pairs
    for i in range(keep):
        m.body[i].load_state_dict(base.body[i].state_dict())
    m.body[-1].load_state_dict(base.body[-1].state_dict())
    return m


def _crops(job):
    """Random 192 px crops of one picture; synthetic covers are centred on a text line 60% of the time."""
    path, boxes, n, seed = job
    rng = np.random.default_rng(seed)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < HR:
        return []
    out = []
    for _ in range(n):
        im = img
        if boxes is None and rng.random() < 0.3:  # zoom out a little: more layout per patch, like a whole small cover
            f = rng.uniform(0.5, 1)
            if min(img.shape[:2]) * f >= HR:
                im = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        f = 1.0 if boxes is None else im.shape[1] / 1024  # boxes are in 1024 px synth coordinates
        if boxes and rng.random() < 0.6:  # type is what breaks first
            x0, y0, x1, y1, _ = boxes[rng.integers(len(boxes))]
            cx, cy = rng.integers(int(x0 * f), max(int(x0 * f) + 1, int(x1 * f))), int((y0 + y1) / 2 * f)
            x, y = int(np.clip(cx - HR // 2, 0, w - HR)), int(np.clip(cy - HR // 2, 0, h - HR))
        else:
            x, y = rng.integers(0, w - HR + 1), rng.integers(0, h - HR + 1)
        out.append(im[y:y + HR, x:x + HR, ::-1])  # RGB
    return out


def make_patches(cc_dir, synth_dir, out, per_cc=8, per_synth=6):
    """Cut every training crop once into a uint8 memmap: decoding a whole PNG per sample starved the GPU."""
    from multiprocessing import Pool
    png = lambda d: sorted(p for p in Path(d).glob("*.png") if not p.name.startswith("._"))
    boxes = json.loads((Path(synth_dir) / "boxes.json").read_text())
    jobs = [(p, None, per_cc, i) for i, p in enumerate(png(cc_dir))]
    jobs += [(p, boxes.get(p.name, []), per_synth, 10**6 + i) for i, p in enumerate(png(synth_dir))]
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(sum(j[2] for j in jobs), HR, HR, 3))
    k = 0
    with Pool(8) as pool:  # written as they come, so the crops never all sit in memory
        for (_, _, n, _), cs in zip(jobs, pool.imap(_crops, jobs, chunksize=8)):
            for c in cs or [arr[k - 1]] * n:  # an unreadable picture repeats the crop before it
                arr[k] = c
                k += 1
    arr.flush()
    print(k, "crops ->", out)


class Patches(Dataset):
    def __init__(self, path, length=10**7):
        self.path, self.length, self.arr = path, length, None

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if self.arr is None:  # open per worker
            self.arr = np.load(self.path, mmap_mode="r")
        rng = np.random.default_rng((i * 7919 + int(time.time() * 1e6)) % 2**32)
        hr = self.arr[rng.integers(len(self.arr))].astype(np.float32) / 255
        if rng.random() < 0.5:
            hr = hr[:, ::-1]
        hr = np.ascontiguousarray(hr)
        lr = degrade(hr, rng)
        return torch.from_numpy(lr).permute(2, 0, 1), torch.from_numpy(hr).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--percep", type=float, default=1.0)
    ap.add_argument("--convs", type=int, default=12)
    ap.add_argument("--l1", type=float, default=1.0, help="weight of L1 to the HR target")
    ap.add_argument("--distill", type=float, default=0.0, help="weight of L1 to realesr-general-x4v3's output")
    ap.add_argument("--stop", type=int, help="stop early at this step (the schedule still spans --steps)")
    ap.add_argument("--init", help="start from this checkpoint instead of the truncated base")
    ap.add_argument("--patches", default="data/patches_hr.npy")
    ap.add_argument("--make-patches", action="store_true", help="cut data/train_cc + data/synth_train into --patches")
    ap.add_argument("--out", default="runs/v1")
    a = ap.parse_args()
    if a.make_patches:
        return make_patches("data/train_cc", "data/synth_train", a.patches)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a)))
    dev = "mps"
    import torchvision
    vgg = torchvision.models.vgg16(weights="DEFAULT").features[:16].to(dev).eval()  # up to relu3_3
    for p in vgg.parameters():
        p.requires_grad_(False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def percep(a, b):
        with torch.autocast("mps", dtype=torch.float16):
            return F.l1_loss(vgg((a - mean) / std), vgg((b - mean) / std)).float()
    model = student_from_base(a.convs).to(dev).train()
    if a.init:
        model.load_state_dict(torch.load(a.init)["model"])
    teacher = load_base().to(dev).eval() if a.distill else None
    ema = student_from_base(a.convs).to(dev).eval()
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.02, anneal_strategy="cos")
    dl = DataLoader(Patches(a.patches), batch_size=a.batch, num_workers=8, persistent_workers=True, prefetch_factor=4)
    t0, log = time.time(), open(out / "train.log", "a")
    for step, (lr, hr) in enumerate(dl, 1):
        lr, hr = lr.to(dev), hr.to(dev)
        y = model(lr)
        l1 = F.l1_loss(y, hr)
        lp = percep(y, hr)
        loss = a.l1 * l1 + a.percep * lp
        if teacher is not None:
            with torch.no_grad():
                t = teacher(lr)
            ld = F.l1_loss(y, t)
            loss = loss + a.distill * ld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        if step % 200 == 0:
            msg = f"step {step} l1 {l1.item():.4f} vgg {lp.item():.4f} {f"teach {ld.item():.4f} " if teacher is not None else ""}lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
        if step % 5000 == 0 or step in (a.steps, a.stop):
            torch.save({"shape": (64, a.convs), "model": {k: v.cpu() for k, v in ema.state_dict().items()}}, out / f"ema_{step}.pt")
        if step in (a.steps, a.stop):
            break


if __name__ == "__main__":
    main()
