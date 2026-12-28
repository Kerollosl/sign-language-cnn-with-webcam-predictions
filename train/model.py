"""Small causal convolution network with a CTC head. It never looks ahead, so it can run live."""
import torch
from torch import nn
from torch.nn import functional as F

from features import DIM


class Block(nn.Module):
    def __init__(self, width, kernel, dilation, drop):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.depthwise = nn.Conv1d(width, width, kernel, dilation=dilation, groups=width, bias=False)
        self.norm = nn.BatchNorm1d(width)
        self.expand = nn.Linear(width, width * 2)
        self.project = nn.Linear(width * 2, width)
        self.drop = nn.Dropout1d(drop)  # drops whole channels

    def forward(self, x):
        y = self.norm(self.depthwise(F.pad(x, (self.pad, 0))))
        y = self.project(F.silu(self.expand(y.transpose(1, 2))))
        return x + self.drop(y.transpose(1, 2))


class Speller(nn.Module):
    def __init__(self, classes, width=192, kernel=7, dilations=(1, 2, 4, 1, 2, 4, 1, 2), drop=0.1):
        super().__init__()
        self.config = dict(width=width, kernel=kernel, dilations=list(dilations))
        self.stem = nn.Conv1d(DIM, width, 3, bias=False)
        self.norm = nn.BatchNorm1d(width)
        self.blocks = nn.ModuleList(Block(width, kernel, d, drop) for d in dilations)
        self.head = nn.Linear(width, classes)

    def forward(self, x):  # (batch, frames, DIM) -> (batch, frames, classes)
        x = F.silu(self.norm(self.stem(F.pad(x.transpose(1, 2), (2, 0)))))
        for block in self.blocks:
            x = block(x)
        return self.head(x.transpose(1, 2))
