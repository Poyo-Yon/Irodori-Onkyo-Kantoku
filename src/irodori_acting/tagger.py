"""CPU inference for the luna-cadence checkpoint."""

import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import DistilBertConfig, DistilBertModel

from . import cadence, native, readings, sequence, spans
from ._line.distilbert_japanese_tokenizer import DistilBertJapaneseTokenizer

_ASSETS = Path(__file__).parent / "assets"
_INTIMATE = {
    "intimate",
    "breathy",
    "teasing",
    "soft breathy giggle",
    "soft breathy exhale",
    "kissing sound",
}


def _load_model(assets):
    weights = assets / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(
            "モデルがありません。GitHub Releases のモデル同梱版 wheel をインストールしてください。"
        )
    config = DistilBertConfig.from_pretrained(assets, local_files_only=True)
    config._attn_implementation = "eager"
    net = nn.ModuleList(
        [
            native.SentenceModel(DistilBertModel(config), 4),
            readings.Opening(readings.Views(260), readings.Views(260)),
            readings.Adapter(408),
            readings.Later(335),
            sequence.ActingCRF(408, 24),
            spans.SpanHead([spans.Effects(config.dim * 4) for _ in range(3)]),
            nn.ModuleDict(
                {
                    key: nn.ModuleList(cadence.Insertion(131, 35, width) for _ in range(3))
                    for key, width in (("voice", native.D), ("sound", native.E - 1))
                }
            ),
        ]
    )
    net.load_state_dict(load_file(weights, device="cpu"), assign=True)
    net.eval()
    return ((tuple(net[:5]), net[5]), net[6])


def _safe_chunks(value):
    # Keep scopes and isolated sounds inside Irodori's 50-character chunks.
    def complete(part):
        return part.count("<") % 2 == 0 and bool(native.TAGS.sub("", part).strip())

    start = count = 0
    for index, char in enumerate(value):
        if not char.isspace():
            count += 1
        if count >= 50 and char in "。．.!！?？\n\r":
            if not complete(value[start : index + 1]):
                return False
            start, count = index + 1, 0
    return start == len(value) or complete(value[start:])


def _validate(tagged, text, allow_intimate):
    original, (tones, events, ranges) = native.parse(tagged)
    if original != text:
        raise ValueError("タグを除いた結果が元のセリフと一致しません。")
    if not allow_intimate:
        tones = {i: tuple(t for t in tags if t not in _INTIMATE) for i, tags in tones.items()}
        tones = {i: tags for i, tags in tones.items() if tags}
        events = {i: t for i, t in events.items() if t not in _INTIMATE}
        tagged = native.render(text, (tones, events, ranges))
    if not _safe_chunks(tagged):
        tagged = re.sub(r"<[^>]*>", "", tagged)
    if not _safe_chunks(tagged):
        tagged = re.sub(r"\[[^\]]+\]\Z", "", tagged)
    return tagged if _safe_chunks(tagged) else text


class ActingTagger:
    """Load once, then call predict with an untagged line and optional context."""

    def __init__(self, *, allow_intimate: bool = False):
        self.allow_intimate = allow_intimate
        with torch.device("cpu"):
            self._model = _load_model(_ASSETS)
        self._tokenizer = DistilBertJapaneseTokenizer.from_pretrained(
            _ASSETS, local_files_only=True
        )
        self._options = json.loads((_ASSETS / "options.json").read_text(encoding="utf-8"))

    @torch.inference_mode()
    def predict(self, text: str, context: str = "") -> str:
        """Return the original line with optional Irodori tags. Never include the context."""
        if not isinstance(text, str) or not isinstance(context, str):
            raise TypeError("text と context は文字列で指定してください。")
        if not text.strip() or any(c in text for c in "[]<>"):
            raise ValueError("タグや半角の [] <> を含まないセリフを入力してください。")
        with torch.device("cpu"):
            tagged = cadence.tag(self._model, self._tokenizer, self._options, text, context)
        return _validate(tagged, text, self.allow_intimate)
