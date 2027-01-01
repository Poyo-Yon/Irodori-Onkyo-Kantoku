import torch
from torch import nn
from torch.nn import functional as F

from . import readings as dv
from . import sequence as seq
from .native import DIM, WIDTH, D, E, S, intact_words, render
from .readings import capture, place, split, vectors


def inputs(x, style):
    """Use predictions from three readings of each sentence. Reset every neighbor at reply boundaries."""
    n = len(x)
    r = x[:, : 3 * DIM].reshape(n, 3, DIM)
    flags = x[:, 3 * DIM : 3 * DIM + 10]
    first = flags[:, 0].bool()
    last = flags[:, 1].bool()
    old = (~first).float()[:, None, None]
    later = (~last).float()[:, None, None]
    start = first.long().cumsum(0) - 1
    voice, gate, event, span, emit = r.split([D, 1, E, S, 1], 2)
    opened = voice.softmax(2)
    audible = event.softmax(2)
    mix = opened.mean(1)
    global_vars = [
        flags,
        gate.sigmoid().flatten(1),
        emit.sigmoid().flatten(1),
        audible[:, :, 0],
        span.softmax(2)[:, :, 0],
    ]
    if style == "voice":
        logits = voice
        dist = opened
        prior = (0.28 * voice[:, 0] + 0.48 * voice[:, 1] + 0.24 * voice[:, 2]).log_softmax(1)
    elif style == "sound":
        logits = event[:, :, 1:]
        dist = audible[:, :, 1:]
        prior = (event[:, 0, 1:] - event[:, 0, :1]).clamp(-10, 5)
    else:
        raise KeyError(style)
    previous = dist.roll(1, 0) * old
    begin = dist[first][start]
    post = dist.roll(-1, 0) * later
    evidence = logits.log_softmax(2).clamp_min(-12.0) / 5.0
    prev = opened.roll(1, 0) * old
    roll = opened.roll(-1, 0) * later
    gap = dist.topk(2, 2).values
    peak = dist.amax(2, keepdim=True)
    indicator = torch.cat(
        [
            dist,
            evidence,
            previous,
            begin,
            post,
            dist - previous,
            dist - begin,
            (dist == peak).float(),
            (previous == previous.amax(2, keepdim=True)).float() * old,
            dist * previous,
            dist * begin,
            dist.amax(1, keepdim=True),
            dist.amin(1, keepdim=True),
        ],
        1,
    ).transpose(1, 2)
    global_vars.extend(
        [
            peak[:, :, 0],
            gap[:, :, 0] - gap[:, :, 1],
            (opened * prev).sum(-1),
            (opened * roll).sum(-1),
            (opened * opened[first][start]).sum(-1),
            mix,
            prev.mean(1),
            opened[first][start].mean(1),
            audible.mean(1),
            span.softmax(2).mean(1),
        ]
    )
    return torch.cat(global_vars, 1), indicator, prior


class Insertion(nn.Module):
    def __init__(self, u, d, k):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(d, 20), nn.GELU(), nn.Linear(20, 12))
        self.context = nn.Sequential(
            nn.Linear(u, 64), nn.GELU(), nn.Dropout(0.17), nn.Linear(64, 12)
        )
        self.offset = nn.Parameter(torch.zeros(k, 12))
        self.bias = nn.Parameter(torch.zeros(k))
        self.output = nn.Sequential(nn.GELU(), nn.Linear(12, 1))
        self.on = nn.Linear(u, 1)
        self.shift = nn.Linear(u, k)
        self.scale = nn.Parameter(torch.tensor(0.8))

    def forward(self, z):
        g, local, prior = z
        h = self.local(local) + self.context(g)[:, None] + self.offset
        return (
            self.scale * prior + self.output(h).squeeze(-1) + self.bias + self.on(g) + self.shift(g)
        )


def probability(logits):
    return F.pad(logits, (1, 0)).softmax(1)[:, 1:]


def scores(heads, style, x):
    z = inputs(x, style)
    return torch.stack([probability(m(z)) for m in heads[style]]).mean(0)


def supplement(current, proposed, minimum, threshold):
    # Both thresholds are on their original scales. Keep a confident existing reading.
    needs = (current.amax(1, keepdim=True) < minimum) & (
        proposed.amax(1, keepdim=True) >= threshold
    )
    return torch.where(needs, proposed * (0.8 / threshold), current)


@torch.inference_mode()
def tag(model_group, tok, opts, text, context=""):
    ((nets, spans), heads) = model_group
    base, voice, fx, adjust, chain = nets
    row = {"context": context, "text": text}
    pools = {}
    raw, edges = dv.run_views(base, tok, [row], pools=pools)
    x = capture(row, raw)
    if x[0, DIM - 1].sigmoid().item() < opts["voice"]["emit"]:
        return text

    def refine(z, cue):
        v = adjust.refine(z, cue)
        cut = opts["voice"]["continuation"]
        extra = opts["actions"]["voice"][1]
        proposals = scores(heads, "voice", x)[1:]
        chosen = supplement(v[1:], proposals, cut, extra)
        return torch.cat([v[:1], chosen])

    tone = dv.decide(text, edges, x[:, :WIDTH], voice, opts["voice"], refine=refine)
    _, _, ev, scope, tail = fx(vectors(x))
    _, sound, span = seq.infer(chain, seq.prep(x), seq.indices([row]))
    sound = ev.softmax(1).lerp(sound, 0.5)
    scoped = spans(row, pools, scope.softmax(1).lerp(span, 0.5))
    if len(x) > 1:
        base_cut = opts["event"]
        extra = opts["actions"]["sound"][1]
        # Preserve the opening sound, the trailing slot and the per-reply repetition limits.
        proposal = scores(heads, "sound", x)[1:]
        sound[1:, 1:] = sound[1:, 1:].lerp(proposal, 0.5) * (2 * base_cut / (base_cut + extra))
    events, ranges = place(text, split(text), sound, scoped, tail.softmax(1), opts)
    return render(text, intact_words(text, edges, (tone, events, ranges)))
