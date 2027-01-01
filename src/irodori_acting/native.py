import re
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F

DELIVERY = [
    "calm",
    "warm",
    "gentle",
    "bright",
    "excited",
    "amused",
    "playful",
    "surprised",
    "worried",
    "relieved",
    "reassuring",
    "hesitant",
    "shy",
    "sad",
    "apologetic",
    "frustrated",
    "angry",
    "firm",
    "serious",
    "urgent",
    "weary",
    "intimate",
    "breathy",
    "teasing",
    "tender",
]
EVENT = [
    "soft inhale",
    "soft exhale",
    "soft sigh",
    "quick gasp",
    "brief pause",
    "soft chuckle",
    "shaky exhale",
    "soft breathy giggle",
    "soft breathy exhale",
    "kissing sound",
]
SCOPE = ["soft", "whisper", "slow", "fast", "forceful", "emphasis", "stress"]
PUNCT = "、。！？!?…，,；;：:\n"
TAGS = re.compile("\\[([^\\[\\]\\r\\n]+)\\]|<(/?)([a-z]+)>")
BREAKS = re.compile("[。！？!?]+[」』”’]*\\s*")
D = 25
E = 11
S = 8
DIM = 46
WIDTH = 148
BATCH = 16


def parse(tagged):
    text = ""
    last = 0
    active = None
    tones, events, ranges = {}, {}, []
    for m in TAGS.finditer(tagged):
        text += tagged[last : m.start()]
        last, at = m.end(), len(text)
        value, close, kind = m.groups()
        if value in EVENT:
            if at in events:
                raise ValueError("Two events at one position")
            events[at] = value
        elif value:
            tags = tuple(s.strip() for s in value.split(","))
            if (
                at in tones
                or not 1 <= len(tags) <= 2
                or len(set(tags)) != len(tags)
                or not set(tags).issubset(DELIVERY)
            ):
                raise ValueError("Unexpected delivery " + value)
            tones[at] = tags
        elif kind not in SCOPE:
            raise ValueError("Unknown scope " + kind)
        elif close:
            if not active or active[0] != kind or active[1] == at:
                raise ValueError("Missing start or empty scope")
            ranges.append((active[1], at, kind))
            active = None
        elif active:
            raise ValueError("Nested scopes are outside this training set")
        else:
            active = kind, at
    text += tagged[last:]
    if not text.strip() or active or len(text) in tones or any(c in text for c in "[]<>"):
        raise ValueError("Malformed tagged text")
    return text, (tones, events, ranges)


def render(text, annotation):
    tones, events, ranges = annotation
    openings = {a: name for a, b, name in ranges}
    closings = {b: name for a, b, name in ranges}
    out = []
    for i in range(len(text) + 1):
        if i in closings:
            out.append(f"</{closings[i]}>")
        if i in events:
            out.append("[" + events[i] + "]")
        name = openings.get(i)
        if name in ("soft", "whisper"):
            out.append(f"<{name}>")
        if i in tones:
            out.append("[" + ", ".join(tones[i]) + "]")
        if name and name not in ("soft", "whisper"):
            out.append(f"<{name}>")
        out.append(text[i : i + 1])
    result = "".join(out)
    if parse(result) != (text, annotation):
        raise ValueError("Lost text or tags during rendering")
    return result


def clauses(text):
    # Text alone decides which words share local context. Annotated spans are never inputs.
    start = 0
    for i in range(1, len(text)):
        if text[i - 1] in PUNCT and text[i] not in PUNCT + "」』”’" and not text[i].isspace():
            yield start, i
            start = i
    yield start, len(text)


def sentence_starts(text):
    return [0] + [m.end() for m in BREAKS.finditer(text) if m.end() < len(text)]


def words(tok, text, ids):
    # MeCab uses NFKC. Map its surfaces back to original characters, even when a
    # single original character expands into several normalized ones.
    to_char = [i for i, ch in enumerate(text) for _ in unicodedata.normalize("NFKC", ch)]
    norm = "".join(unicodedata.normalize("NFKC", ch) for ch in text)
    at = 0
    edges = {0, len(text)}
    offsets = [None] * len(text)
    for token in tok.word_tokenizer.tokenize(norm):
        while at < len(norm) and norm[at].isspace():
            at += 1
        if token not in (norm[at : at + len(token)], norm[at : at + len(token)].lower()):
            raise ValueError("Unable to align tokenizer output")
        sub = tok.convert_tokens_to_ids(tok.subword_tokenizer.tokenize(token))
        if not sub:
            raise ValueError("Empty word")
        if at == 0 or to_char[at - 1] != to_char[at]:
            edges.add(to_char[at])
        for j in range(len(token)):
            i = to_char[at + j]
            if offsets[i] is None:
                offsets[i] = len(ids) + min(j * len(sub) // len(token), len(sub) - 1)
        at += len(token)
        ids.extend(sub)
        if at == len(to_char) or to_char[at - 1] != to_char[at]:
            edges.add(to_char[at - 1] + 1)
    if norm[at:].strip():
        raise ValueError("Unaligned suffix")
    for i in reversed(range(len(text))):
        if offsets[i] is None:
            offsets[i] = offsets[i + 1] if i + 1 < len(text) else len(ids)
    return offsets, edges


def encode(tok, context, text):
    if not text.strip() or any(ch in text for ch in "[]<>"):
        raise ValueError("Provide an untagged reply")
    ids = [tok.cls_token_id, *tok.encode(context, add_special_tokens=False), tok.sep_token_id]
    left = len(ids) - 1
    positions, edges = words(tok, text, ids)
    positions.append(len(ids))
    ids.append(tok.sep_token_id)
    if len(ids) > 512:
        raise ValueError("Input exceeds 512 tokens")
    bounds, flags = [], []
    for a, b in clauses(text):
        lo, hi = positions[a], min(positions[b - 1] + 1, len(ids))
        for i in range(a, b + (b == len(text))):
            p = positions[i - 1] if i else left
            bounds.append((p, positions[i], lo, hi))
            flags.append(
                [
                    i == 0,
                    i == len(text),
                    i == a,
                    p != positions[i],
                    i > 0 and text[i - 1] in "。！？!?",
                    i > 0 and text[i - 1] in "、，,…",
                    i < len(text) and text[i] in PUNCT,
                ]
            )
    return {
        "ids": torch.tensor(ids),
        "edges": edges,
        "bounds": torch.tensor(bounds),
        "flags": torch.tensor(flags, dtype=torch.float),
    }


def batch(items):
    ids = nn.utils.rnn.pad_sequence([x["ids"] for x in items], batch_first=True)
    if "states" in items[0]:
        src = nn.utils.rnn.pad_sequence([x["states"] for x in items], batch_first=True)
    else:
        src = ids
    bounds = torch.cat([F.pad(x["bounds"], (1, 0), value=i) for i, x in enumerate(items)])
    return src, ids.ne(0).long(), bounds, torch.cat([x["flags"] for x in items])


def intact_words(text, edges, annotation):
    """Drop insertions splitting a word. Volume and speed must cover whole phrases."""
    tones, events, ranges = annotation
    allowed = {
        i
        for i in edges
        if i in (0, len(text))
        or (
            text[i] not in "ぁぃぅぇぉゃゅょァィゥェォャュョー\u200d\ufe0f"
            and not unicodedata.combining(text[i])
            and text[i - 1] != "\u200d"
        )
    }
    openings = {a for a, b in clauses(text)}
    stops = {len(text)} | openings
    for a, b in clauses(text):
        stops.add(a + len(text[a:b].rstrip(PUNCT + " ")))
    return (
        {i: t for i, t in tones.items() if i in allowed},
        {i: e for i, e in events.items() if i in allowed},
        [
            (a, b, s)
            for a, b, s in ranges
            if a in allowed
            and b in allowed
            and (s in ("emphasis", "stress") or (a in openings and b in stops))
        ],
    )


def example(tok, row):
    text = row["text"]
    ex = encode(tok, row.get("context", ""), text)
    # Pool over each complete sentence, including its final punctuation.
    ix = sentence_starts(text)
    spans = []
    positions = ex["bounds"][:, 1].tolist()
    for a, b in zip(ix, ix[1:] + [len(text)]):
        spans.extend([(positions[a], positions[b - 1] + 1)] * (b - a))
    spans.append(spans[-1])
    ex["bounds"] = torch.cat([ex["bounds"], torch.tensor(spans)], dim=1)
    return ex


class SentenceModel(nn.Module):
    def __init__(self, encoder, depth):
        super().__init__()
        self.encoder = encoder
        self.depth = depth
        d = encoder.config.dim

        def block(m, k):
            return nn.Sequential(
                nn.LayerNorm(m),
                nn.Dropout(0.14),
                nn.Linear(m, 320),
                nn.GELU(),
                nn.LayerNorm(320),
                nn.Dropout(0.2),
                nn.Linear(320, k),
            )

        self.cue = block(4 * d + 7, 1 + len(DELIVERY))
        self.other = block(3 * d + 7, 2 + len(EVENT) + len(SCOPE))
        self.use_tags = nn.Sequential(nn.Dropout(0.1), nn.Linear(3 * d, 1))

    def prefix(self, ids, mask):
        h = self.encoder.embeddings(input_ids=ids)
        for layer in self.encoder.transformer.layer[: self.depth]:
            h = layer(h, attn_mask=mask)[0]
        return h

    def forward(self, src, mask, bounds, flags, *, return_pools=False):
        h = self.prefix(src, mask) if src.ndim == 2 else src
        for layer in self.encoder.transformer.layer[self.depth :]:
            h = layer(h, attn_mask=mask)[0]
        n, prev, pos, a, b, sa, sb = bounds.T
        sums = F.pad(h.cumsum(1), (0, 0, 1, 0))

        def pool(n, x, y):
            return (sums[n, y] - sums[n, x]) / (y - x).clamp_min(1).unsqueeze(-1)

        first = flags[:, 0].bool()
        idx = n[first]
        # Context can be empty. The prefix sums then yield an all-zero vector.
        context = pool(idx, torch.ones_like(idx), prev[first])
        reply = pool(idx, pos[first], mask.sum(1) - 1)
        local = pool(n, a, b)
        phrase = pool(n, sa, sb)
        emit = self.use_tags(torch.cat([h[:, 0], context, reply], -1))
        cue = self.cue(torch.cat([h[n, pos], context[n], local, phrase, flags * 5], -1))
        rest = self.other(torch.cat([h[n, prev], h[n, pos], local, flags * 5], -1))
        logits = torch.cat([cue, rest, emit[n]], -1)
        if return_pools:
            return logits, torch.cat([phrase, h[n, pos], context[n]], -1)
        return logits


def ordered(examples, shuffle=None):
    ids = list(range(len(examples)))
    if shuffle:
        shuffle.shuffle(ids)
    for i in range(0, len(ids), BATCH * 8):
        ids[i : i + BATCH * 8] = sorted(
            ids[i : i + BATCH * 8], key=lambda j: len(examples[j]["ids"])
        )
    result = [ids[i : i + BATCH] for i in range(0, len(ids), BATCH)]
    if shuffle:
        shuffle.shuffle(result)
    return result
