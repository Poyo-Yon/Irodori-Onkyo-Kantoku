import torch
from torch import nn
from torch.nn import functional as F

from .native import DIM, D, E, S
from .readings import split, vectors

STATES = 1 + D


def indices(records):
    sizes = torch.tensor([len(split(r["text"])) for r in records])
    starts = sizes.cumsum(0) - sizes
    offsets = torch.arange(int(sizes.max()))
    return torch.where(offsets[None] < sizes[:, None], starts[:, None] + offsets[None], -1)


def prep(x):
    z, raw, ev, sc, flags, _ = vectors(x)
    scores = x[:, : 3 * DIM].reshape(-1, 3, DIM)
    first = flags[:, 0:1]
    last = flags[:, 1:2]
    p = raw.softmax(-1)
    # Evaluate support for continuing in the previous tone versus a new cue.
    prev = p.roll(1, 0) * (1 - first[:, :, None])
    follow = p.roll(-1, 0) * (1 - last[:, :, None])
    before = p[first[:, 0].bool()][first[:, 0].long().cumsum(0) - 1]
    rank = p.max(-1, keepdim=True).values
    relative = (raw - raw.max(-1, keepdim=True).values).clamp_min(-10) / 10
    words = (
        torch.cat([p, prev, follow, before, p - prev, p * prev, relative, p - rank], 1)
        .transpose(1, 2)
        .contiguous()
    )
    style = (
        (0.31 + 0.34 * first) * raw[:, 0]
        + (0.48 - 0.30 * first) * raw[:, 1]
        + (0.21 - 0.04 * first) * raw[:, 2]
    )
    return z, words, style, scores[:, 0, D : D + 1], ev, sc


def forward_paths(change, hold, idx):
    # State 0 means no voice set yet. Holds preserve state, all overt cues choose 1..D.
    n = len(idx)
    alpha = hold.new_full((n, STATES), -1e4)
    alpha[:, 0] = 0.0
    history = []
    for col in idx.T:
        history.append(alpha)
        edge = (alpha[:, :, None] + change[col]).logsumexp(1)
        after = torch.logaddexp(alpha + hold[col], F.pad(edge, (1, 0), value=-1e4))
        alpha = torch.where((col >= 0)[:, None], after, alpha)
    return alpha.logsumexp(1), history


def backward_paths(change, hold, idx, logz, history):
    beta = hold.new_zeros((len(idx), STATES))
    active = torch.zeros_like(hold)
    begin = torch.zeros_like(hold[:, 1:])
    for k in range(idx.size(1) - 1, -1, -1):
        ix = idx[:, k]
        valid = ix >= 0
        a = history[k]
        by = change[ix] + beta[:, None, 1:]
        p = (by + a[:, :, None] - logz[:, None, None]).logsumexp(1).exp()
        stable = (a + hold[ix] + beta - logz[:, None]).exp()
        active[ix[valid]] = (stable + F.pad(p, (1, 0)))[valid]
        begin[ix[valid]] = p[valid]
        before = torch.logaddexp(beta + hold[ix], by.logsumexp(2))
        beta = torch.where(valid[:, None], before, beta)
    return active, begin


class ActingCRF(nn.Module):
    def __init__(self, m, h):
        super().__init__()
        self.frame = nn.Sequential(
            nn.LayerNorm(m),
            nn.Dropout(0.18),
            nn.Linear(m, 160),
            nn.GELU(),
            nn.Dropout(0.16),
            nn.Linear(160, D + 3 + E + S),
        )
        self.delivery = nn.Sequential(
            nn.Linear(h, 48), nn.GELU(), nn.Dropout(0.13), nn.Linear(48, 2)
        )
        self.link = nn.Parameter(torch.zeros(STATES, D))
        self.event = nn.Parameter(torch.zeros(STATES, E))
        self.span = nn.Parameter(torch.zeros(STATES, S))
        self.hold_offset = nn.Parameter(torch.zeros(STATES))
        self.register_buffer("same", torch.eye(STATES)[:, 1:] * -3.0)

    def forward(self, args):
        z, words, style, starts, e, s = args
        voice, start, hold, blank, evt, scope = self.frame(z).split((D, 1, 1, 1, E, S), 1)
        salience = self.delivery(words)
        tone = (0.66 * style + voice + salience[:, :, 0]).log_softmax(-1)
        shift = start + 0.53 * starts
        snd = evt + 0.46 * e
        part = scope + 0.48 * s
        ev = snd[:, None] + self.event[None] * 3.0
        sp = part[:, None] + self.span[None] * 3.0
        # Marginalize event and scope choices. The common normalizer cancels.
        evidence = (
            ev.logsumexp(-1)
            - snd.logsumexp(-1, keepdim=True)
            + sp.logsumexp(-1)
            - part.logsumexp(-1, keepdim=True)
        )
        change = (
            (tone + shift + evidence[:, 1:])[:, None, :] + self.link[None] * 2.0 + self.same[None]
        )
        fixed = torch.cat((blank, hold + salience[:, :, 1]), 1) + self.hold_offset + evidence
        return change, fixed, ev, sp


@torch.no_grad()
def infer(net, inputs, idx):
    change, hold, e, s = net(inputs)
    norm, hist = forward_paths(change, hold, idx)
    active, begin = backward_paths(change, hold, idx, norm, hist)
    if not torch.allclose(active.sum(1), torch.ones(len(begin)), atol=1.0e-4):
        raise ValueError("bad marginals")

    def marginalized(z):
        return (z.softmax(2) * active[:, :, None]).sum(1)

    return begin, marginalized(e), marginalized(s)
