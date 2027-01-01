import torch
from torch import nn

from .native import (
    DELIVERY,
    DIM,
    EVENT,
    PUNCT,
    SCOPE,
    WIDTH,
    D,
    E,
    S,
    batch,
    example,
    ordered,
    sentence_starts,
)


def split(s):
    starts = sentence_starts(s)
    return list(zip(starts, starts[1:] + [len(s)], strict=True))


def views(row):
    text = row["text"]
    ctx = row.get("context", "")
    yield ctx, text
    prev = ctx
    for a, b in split(text):
        line = text[a:b]
        yield "", line
        yield prev, line
        prev = line


def gather(t, a, b):
    # Voice, start, event, span and reply-level logits in one row.
    content = t[a:b]
    cue = 0.75 * t[a, 1 : 1 + D] + 0.25 * content[:, 1 : 1 + D].mean(0)
    span = 0.35 * t[a, 1 + D + E : -1] + 0.65 * content[:, 1 + D + E : -1].mean(0)
    return torch.cat([cue, t[a, 0:1], t[a, 1 + D : 1 + D + E], span, t[0, -1:]])


def group(row, outputs):
    v = list(views(row))
    ctx, text = v[0]
    full = outputs[v[0]]
    collected = []
    for i, (a, b) in enumerate(split(text)):
        s = gather(full, a, b)
        alone = gather(outputs[v[1 + i * 2]], 0, b - a)
        past = gather(outputs[v[2 + i * 2]], 0, b - a)
        part = text[a:b]
        other = s.new_tensor(
            [
                a == 0,
                b == len(text),
                bool(ctx),
                min(1.0, len(part) / 24),
                len(text) / 100,
                any(c in part for c in "?？"),
                any(c in part for c in "！!"),
                "…" in part,
                "、" in part,
                i == 1,
            ]
        )
        collected.append(torch.cat((s, alone, past, other)))
    return torch.stack(collected)


@torch.inference_mode()
def run_views(net, tok, part, *, pools=None):
    pairs = list(dict.fromkeys(k for r in part for k in views(r)))
    encoded = [example(tok, {"context": c, "text": t}) for c, t in pairs]
    outputs = {}
    plan = ordered(encoded) if len(part) > 1 or len(encoded) > 16 else [list(range(len(encoded)))]
    for ids in plan:
        items = [encoded[i] for i in ids]
        lengths = [len(u["bounds"]) for u in items]
        if pools is None:
            logits = net(*batch(items))
        else:
            logits, states = net(*batch(items), return_pools=True)
            pools.update({pairs[i]: s for i, s in zip(ids, states.split(lengths), strict=True)})
        chunks = logits.split(lengths)
        outputs.update({pairs[i]: s for i, s in zip(ids, chunks, strict=True)})
    return outputs, encoded[0]["edges"]


def features(x):
    shape = x[:, : 3 * DIM].reshape(len(x), 3, DIM)
    raw, begin, ev, sc, emit = shape.split((D, 1, E, S, 1), dim=2)
    flags = x[:, 3 * DIM :]
    current = raw.softmax(-1)
    start = begin.sigmoid()
    prior = current.roll(1, 0) * (1 - flags[:, 0, None, None])
    conf = current.topk(2, dim=-1).values
    match = (current * prior).sum(-1)
    mass = current.max(1).values
    agree = torch.stack(
        [(current[:, a] * current[:, b]).sum(-1) for a, b in [(0, 1), (0, 2), (1, 2)]], -1
    )
    inputs = torch.cat(
        [
            current.flatten(1),
            prior.flatten(1),
            mass,
            ev.softmax(-1).flatten(1),
            sc.softmax(-1).flatten(1),
            start.flatten(1),
            emit.sigmoid().flatten(1),
            match,
            agree,
            conf.flatten(1),
            flags,
        ],
        1,
    )
    return inputs, raw, ev, sc, flags


class Views(nn.Module):
    def __init__(self, width):
        super().__init__()

        def head(n):
            return nn.Sequential(
                nn.LayerNorm(width),
                nn.Dropout(0.13),
                nn.Linear(width, 96),
                nn.GELU(),
                nn.Dropout(0.17),
                nn.Linear(96, n),
            )

        self.switch = head(1)
        self.accent = head(D)
        self.event = head(E)
        self.span = head(S)

    def forward(self, z):
        x, raw, ev, sc, flags = z
        # The isolated view is always present. A later sentence has a different history.
        ratio = flags[:, 0:1]
        prior = (
            (0.35 + 0.27 * ratio) * raw[:, 0] + (0.45 - 0.27 * ratio) * raw[:, 2] + 0.20 * raw[:, 1]
        )
        return (
            self.switch(x)[:, 0],
            self.accent(x) + prior * 0.55,
            self.event(x) + ev[:, 0] * 0.4,
            self.span(x) + sc[:, 0] * 0.38,
        )


def decide(text, edges, x, heads, opts, *, refine=None):
    if x[0, DIM - 1].sigmoid() < opts["emit"]:
        return {}
    z = features(x)
    begin, cue, _, _ = heads(z)
    predicted = cue.softmax(1)
    first = 0.5 * predicted[0] + 0.5 * z[1][0, 0].softmax(0)
    local = (z[1][:, 1] / 0.95).softmax(1)
    subsequent = predicted * (1 - opts["blend"]) + local * opts["blend"]
    if refine is not None and len(subsequent) > 1:
        subsequent = refine(z, cue)
    out = {}
    values, ids = first.topk(2)
    confidence = begin[0].sigmoid().item()
    if confidence * values[0].item() >= opts["first"]:
        out[0] = tuple(
            DELIVERY[j]
            for rank, j in enumerate(ids.tolist())
            if not rank or confidence * values[rank].item() >= opts["second"]
        )
    previous = set(out.get(0, ()))
    for i, (a, _) in enumerate(split(text)[1:], 1):
        v, k = subsequent[i].topk(2)
        choice = DELIVERY[int(k[0])]
        if v[0].item() >= opts["continuation"] and previous != {choice} and a in edges:
            out[a] = (choice,)
            previous = {choice}
    return out


def capture(row, outputs):
    """Both sides of each sentence boundary, plus evidence for the same sound at the end."""
    features = group(row, outputs)
    raw = outputs[row["context"], row["text"]]
    ix = split(row["text"])
    return torch.cat((features, raw[[b for _, b in ix]]), 1)


def vectors(evidence):
    x, raw, ev, sc, flags = features(evidence[:, :WIDTH])
    head = flags[:, 0:1]
    tail = flags[:, 1:2]
    shift = evidence[:, D : D + 1].sigmoid()
    gate = evidence[:, DIM - 1 : DIM].sigmoid()

    def prev(v):
        return v.roll(1, 0) * (1 - head)

    def follow(v):
        return v.roll(-1, 0) * (1 - tail)

    def first(v):
        return v[head[:, 0].bool()][head[:, 0].long().cumsum(0) - 1]

    voice = (0.65 * raw[:, 0] + 0.35 * raw[:, 1]).softmax(1)
    sound = ev[:, 0].softmax(1)
    span = sc[:, 0].softmax(1)
    local = raw[:, 1].softmax(1)
    # A sigh before a new thought can also be the end of the preceding reaction.
    look = torch.cat([voice, sound, span, flags, shift], 1)
    ends = evidence[:, WIDTH + 1 + D : WIDTH + 1 + D + E]
    extra = torch.cat(
        (
            first(voice),
            prev(sound),
            prev(span),
            prev(flags),
            follow(look),
            prev(shift),
            gate,
            shift,
            prev(voice) * local,
            ends.softmax(1),
        ),
        1,
    )
    return torch.cat((x, extra), 1), raw, ev[:, 0], sc[:, 0], flags, ends


class Adapter(nn.Module):
    def __init__(self, width):
        super().__init__()

        def head(count):
            return nn.Sequential(
                nn.LayerNorm(width),
                nn.Dropout(0.18),
                nn.Linear(width, 80),
                nn.GELU(),
                nn.Dropout(0.23),
                nn.Linear(80, count),
            )

        self.voice = head(D + 1)
        self.effects = head(E + S + E)

    def forward(self, inputs):
        x, raw, e, s, flags, end = inputs
        v = self.voice(x)
        sound, span, tail = self.effects(x).split((E, S, E), 1)
        # Each decision retains the relative likelihood of the full conversation.
        first = flags[:, 0:1]
        ref = (
            (0.34 + 0.27 * first) * raw[:, 0] + (0.48 - 0.27 * first) * raw[:, 1] + 0.18 * raw[:, 2]
        )
        return v[:, 0], v[:, 1:] + 0.62 * ref, sound + 0.47 * e, span + 0.48 * s, tail + 0.5 * end


def place(text, ends, ev, scope, final, opts):
    sounds = {}
    scores = {}
    spans = []
    minimum, punctuation = opts["scope"]
    for i, (a, b) in enumerate(ends):
        p, k = ev[i, 1:].max(0)
        if p.item() >= opts["event"]:
            sounds[a] = EVENT[k.item()]
            scores[a] = p.item()
        j = a + len(text[a:b].rstrip(PUNCT + " 」』”’"))
        p, k = scope[i, 1:].max(0)
        kind = SCOPE[k.item()]
        if j - a >= 2 and kind not in ("emphasis", "stress") and p.item() >= minimum:
            spans.append((a, b if punctuation else j, kind))
    p, k = final[-1, 1:].max(0)
    if p.item() >= opts["event"]:
        sounds[len(text)] = EVENT[k.item()]
        scores[len(text)] = p.item()
    if "sound_limits" in opts:
        # Compete within one native sound across the entire reply, including the trailing slot.
        remaining = opts["sound_limits"].copy()
        for at in sorted(sounds, key=scores.__getitem__, reverse=True):
            name = sounds[at]
            if remaining[name] > 0:
                remaining[name] -= 1
            else:
                del sounds[at]
    return sounds, spans


def pair(z, cue):
    _, raw, _, _, flags = z
    related = torch.where(flags[:, :1].bool(), raw[:, 0], raw[:, 1] / 0.95)
    return torch.stack((cue, related), dim=1)


def choices(logits, temperature=1.0):
    return (logits / temperature).softmax(-1).mean(1)


def focus_input(z):
    f, raw, *_ = z
    gaps = (raw - raw.max(-1, keepdim=True).values).clamp_min(-10) * 0.1
    return torch.cat([f, gaps.flatten(1)], 1)


class Later(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.adjust = nn.Sequential(
            nn.LayerNorm(width),
            nn.Dropout(0.14),
            nn.Linear(width, 192),
            nn.GELU(),
            nn.Dropout(0.17),
            nn.Linear(192, D),
        )
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, x, prior):
        return prior + self.adjust(x)[:, None, :]

    def refine(self, z, cue):
        logits = pair(z, cue)
        later = self(focus_input(z)[1:], logits[1:])
        return choices(torch.cat((logits[:1], later)))


class Opening(nn.Module):
    """Use the new reading only for the opening. Keep the original later logits."""

    def __init__(self, old, new):
        super().__init__()
        self.old = old
        self.new = new

    def forward(self, z):
        start, cue, sound, scope = self.old(z)
        # A batch may contain several replies. The last features tensor has the per-reply start bit.
        openings = torch.where(z[-1][:, 0].bool())[0]
        first, voice, _, _ = self.new([v[openings] for v in z])
        return (
            start.index_copy(0, openings, first),
            cue.index_copy(0, openings, voice),
            sound,
            scope,
        )
