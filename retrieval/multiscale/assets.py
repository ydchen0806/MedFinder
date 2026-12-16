"""Fetch only pinned upstream files. Check all bytes before running the upstream model."""

import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


def main():
    here = Path(__file__).resolve().parent
    for name, entry in json.loads((here / "assets.json").read_text()).items():
        dest = Path(name)
        if not dest.is_file():
            source = hf_hub_download(entry["repo"], entry["file"], revision=entry["revision"])
            dest.parent.mkdir(exist_ok=True, parents=True)
            tmp = dest.with_suffix(".pending")
            shutil.copyfile(source, tmp)
            tmp.replace(dest)
        h = hashlib.sha256()
        with dest.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != entry["sha256"]:
            raise ValueError(f"Incorrect upstream file {dest}")
        print("Verified", dest)


if __name__ == "__main__":
    main()
