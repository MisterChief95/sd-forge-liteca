from collections import namedtuple

import torch
import torch.nn as nn


class CompiledBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)

    def forward(self, x, t_emb):
        return x + 0.01 * self.lin(x) * (1.0 + t_emb)


class AnimaLikeDM(nn.Module):
    def __init__(self, n_blocks=16):
        super().__init__()
        self.blocks = nn.ModuleList([CompiledBlock() for _ in range(n_blocks)])

    def forward(self, x, t, transformer_options={}):
        t_emb = t.view(-1, 1, 1)
        for b in self.blocks:
            x = b(x, t_emb)
        return x


BlockOut = namedtuple("BlockOut", "x ctx")


class TupleBlock(nn.Module):
    """Two-stream block returning a namedtuple with constant residuals (forecast is exact)."""

    def __init__(self, idx):
        super().__init__()
        self.idx = idx
        self.calls = 0

    def forward(self, x, ctx):
        self.calls += 1
        return BlockOut(x + 0.1 * (self.idx + 1), ctx + 0.01)


class TupleDM(nn.Module):
    def __init__(self, n_blocks=4):
        super().__init__()
        self.blocks = nn.ModuleList([TupleBlock(i) for i in range(n_blocks)])

    def forward(self, x, t, transformer_options={}):
        ctx = torch.zeros_like(x)
        for b in self.blocks:
            x, ctx = b(x, ctx)
        return x + ctx
