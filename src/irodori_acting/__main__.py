"""One-shot command line interface."""

import argparse
import sys

import torch

from . import ActingTagger


def main():
    # Windows defaults to the legacy code page for redirected output.
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="日本語のセリフに Irodori TTS の演技タグを付けます。"
    )
    parser.add_argument("text", help="読み上げるセリフ")
    parser.add_argument("-c", "--context", default="", help="直前の発言（読み上げません）")
    parser.add_argument("--allow-intimate", action="store_true", help="親密な演技のタグも許可する")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        tagger = ActingTagger(allow_intimate=args.allow_intimate)
        print(tagger.predict(args.text, context=args.context))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
