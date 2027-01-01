"""Run against an installed release with python -m unittest discover -s tests."""

import unittest

import torch

from irodori_acting import ActingTagger
from irodori_acting.native import parse
from irodori_acting.tagger import _validate


class ValidationTests(unittest.TestCase):
    def test_changed_text_is_rejected(self):
        with self.assertRaises(ValueError):
            _validate("[warm]うん。", "はい。", False)

    def test_intimate_tags_are_opt_in(self):
        tagged = "[kissing sound][warm, intimate]おはよう。"
        self.assertEqual(_validate(tagged, "おはよう。", False), "[warm]おはよう。")
        self.assertEqual(_validate(tagged, "おはよう。", True), tagged)

    def test_scope_across_synthesis_boundary(self):
        line = "あ" * 50 + "。またね。"
        self.assertEqual(_validate(f"<slow>{line}</slow>", line, False), line)


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        cls.tagger = ActingTagger()

    def test_readme(self):
        samples = [
            ("チケット、当たったよ！", "[excited]"),
            ("もう会えないかもしれない。", "[sad]"),
            ("あのね、ずっと好きだったんだ。", "[surprised]"),
            ("大丈夫。もう痛くないよ。", "[worried]"),
        ]
        for context, tag in samples:
            with self.subTest(context=context):
                result = self.tagger.predict("本当に？", context=context)
                self.assertEqual(result, tag + "本当に？")

    def test_preserves_reply_without_context(self):
        for text in ("よかった。これで、やっと眠れる。", "はい。", "明日は 10時。忘れないでね！"):
            with self.subTest(text=text):
                self.assertEqual(parse(self.tagger.predict(text))[0], text)

    def test_rejects_invalid_or_oversize_input(self):
        for text in ("　", "[sad]平気。", "<slow>はい。</slow>", "今日の朝ごはん。" * 200):
            with self.subTest(text=text[:10]), self.assertRaises(ValueError):
                self.tagger.predict(text)
