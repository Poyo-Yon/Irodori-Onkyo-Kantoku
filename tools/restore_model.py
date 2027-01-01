"""Copy the verified model from the release wheel into a source checkout."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

EXPECTED = "3d53da32f91c9c9645402a0998322c6207d04604d2136bec1b5b453f544746d6"
MEMBER = "irodori_acting/assets/model.safetensors"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    dest = Path(__file__).resolve().parents[1] / "src" / MEMBER
    with ZipFile(args.wheel) as wheel:
        if wheel.getinfo(MEMBER).file_size != 288045792:
            parser.error("モデルのサイズが一致しません。v0.1.0 の wheel を指定してください。")
        data = wheel.read(MEMBER)
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        parser.error("モデルの SHA-256 が一致しません。")
    with dest.open("xb") as output:
        output.write(data)
    print(dest)


if __name__ == "__main__":
    main()
