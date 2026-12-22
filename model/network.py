"""轻量 U-Net，保留高分辨率的细杆边缘。"""
import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(),
    )


class StrawNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = block(3, 8)
        self.mid = block(8, 16)
        self.deep = block(16, 32)
        self.decode = block(48, 16)
        self.head = nn.Sequential(block(24, 8), nn.Conv2d(8, 1, 1))

    def forward(self, image):
        a = self.edge(image)
        b = self.mid(F.max_pool2d(a, 2))
        c = self.deep(F.max_pool2d(b, 2))
        d = self.decode(torch.cat([b, F.interpolate(c, b.shape[-2:])], 1))
        return self.head(torch.cat([a, F.interpolate(d, a.shape[-2:])], 1))
