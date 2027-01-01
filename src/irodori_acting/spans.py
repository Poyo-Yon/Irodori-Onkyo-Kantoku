import torch
from torch import nn

from . import readings as dv
from .native import E, S


def inputs(row, pools):
    """Sentence pool and opener in context, isolated sentence pool and preceding speech."""
    keys = list(dv.views(row))
    full = pools[keys[0]]
    width = full.size(1) // 3
    parts = []
    for i, (a, _) in enumerate(dv.split(row["text"])):
        isolated = pools[keys[1 + 2 * i]]
        previous = pools[keys[2 + 2 * i]]
        parts.append(
            torch.cat([full[a, : 2 * width], isolated[0, :width], previous[0, 2 * width :]])
        )
    # The training cache stores the same values in half precision.
    return torch.stack(parts).half().float()


class Effects(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("spread", torch.ones(n))
        self.register_buffer("center", torch.zeros(n))
        self.mlp = nn.Sequential(
            nn.Dropout(0.22),
            nn.Linear(n, 176),
            nn.LayerNorm(176),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(176, E + S),
        )

    def forward(self, x):
        return self.mlp(((x - self.center) / self.spread).clamp(-5, 5)).split((E, S), 1)


class SpanHead(nn.ModuleList):
    def forward(self, row, pools, prior):
        z = inputs(row, pools)
        # Sounds are an auxiliary training objective only. Keep the original sound and voice decisions.
        estimated = torch.stack([net(z)[1].softmax(1) for net in self]).mean(0)
        return prior.lerp(estimated, 0.25)
