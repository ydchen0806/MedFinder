"""Index and prepare a local copy of the pinned BIMCV-R archives."""

import argparse
import json
import zipfile
from pathlib import Path

from prepare import records, store
from train_search import META, digest, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path(".."))
    p.add_argument("--manifest", type=Path, default=Path("../pilot25_archives.json"))
    args = p.parse_args()
    data = args.base / "data"
    assert digest(data / "meta_1.zip") == META
    ids = {Path(r["path"]).name: i for i, r in enumerate(records(data / "meta_1.zip"))}
    manifest = json.loads(args.manifest.read_text())
    cache = args.base / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, value in manifest.items():
        assert Path(name).name == name and digest(data / name) == value
        with zipfile.ZipFile(data / name) as z:
            for member in z.infolist():
                if not member.filename.endswith(".nii.gz"):
                    continue
                key = Path(member.filename).name
                assert key not in index
                index[key] = [name]
                i = ids[key]
                if not (cache / f"{i:04d}.npz").exists():
                    store(z.read(member), cache, i)
        print(name, len(index), flush=True)
    assert len(index) == {15: 1921, 17: 2398, 25: 4371, 40: 8069}[len(manifest)]
    write(data / "multiscale_index.json", index)


if __name__ == "__main__":
    main()
