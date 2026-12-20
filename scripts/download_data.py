"""Download the pinned Turkey Kaggle CSV."""
from pathlib import Path
import argparse
import hashlib
import io
import json
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical", action="store_true", help="Also fetch August for historical experiments")
    args = parser.parse_args()
    meta = json.loads((ROOT / "data/source.json").read_text(encoding="utf-8"))
    for source in [meta]+json.loads((ROOT/"reports/extra_sources.json").read_text(encoding="utf-8")):
        if source.get("period") == "August" and not args.historical:
            continue
        download(source)


def download(meta):
    path = ROOT / "data/raw" / meta["filename"]
    if not path.exists():
        with urlopen(meta["download_url"], timeout=90) as response:
            with ZipFile(io.BytesIO(response.read())) as archive:
                content = archive.read(meta["filename"])
        if hashlib.sha256(content).hexdigest()!=meta["sha256"]:
            raise ValueError("Unexpected dataset version")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Kaggle file differs from pinned version; do not reuse split/model.")
    print(f"Dataset ready: {meta['filename']}")


if __name__ == "__main__":
    main()
