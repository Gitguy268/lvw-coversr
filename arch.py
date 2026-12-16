# SRVGGNetCompact, from Real-ESRGAN (BSD-3-Clause, Copyright (c) 2021 Xintao Wang), see NOTICE.
import torch
from torch import nn
from torch.nn import functional as F


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def load_base(path="weights/realesr-general-x4v3.pth"):
    m = SRVGGNetCompact(64, 32, 4)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    m.load_state_dict(sd.get("params", sd))
    return m


if __name__ == "__main__":
    m = load_base()
    print(sum(p.numel() for p in m.parameters()), "params")
    y = m(torch.rand(1, 3, 16, 16))
    assert y.shape == (1, 3, 64, 64)
