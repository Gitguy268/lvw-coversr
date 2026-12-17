"""Grow a 64×N checkpoint to 64×(N+k) without changing its output: k identity conv + PReLU(1) pairs before the last conv.
python scripts/grow.py runs/v2/ema_15000.pt 14 runs/v3/init_14.pt"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from arch import SRVGGNetCompact


def grow(state, shape, convs):
    old = SRVGGNetCompact(*shape)
    old.load_state_dict(state)
    new = SRVGGNetCompact(shape[0], convs)
    keep = 2 + 2 * shape[1]
    for i in range(keep):
        new.body[i].load_state_dict(old.body[i].state_dict())
    with torch.no_grad():
        for i in range(keep, len(new.body) - 1):
            m = new.body[i]
            if isinstance(m, torch.nn.Conv2d):
                m.weight.zero_()
                m.bias.zero_()
                for c in range(m.out_channels):
                    m.weight[c, c, 1, 1] = 1
            else:
                m.weight.fill_(1)
    new.body[-1].load_state_dict(old.body[-1].state_dict())
    x = torch.rand(1, 3, 24, 20)
    with torch.no_grad():
        assert torch.allclose(old(x), new(x), atol=1e-5), "grown model differs"
    return new


if __name__ == "__main__":
    src, convs, dst = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    ck = torch.load(src, map_location="cpu", weights_only=True)
    m = grow(ck["model"], tuple(ck["shape"]), convs)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"shape": (ck["shape"][0], convs), "model": m.state_dict()}, dst)
    print("grown", ck["shape"], "->", (ck["shape"][0], convs), dst)
