"""Verify published MedFinder heads locally without a CT, report, or network call."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(directory, archives):
    """Check the released lock and all six checkpoints against the source tree."""
    here = Path(__file__).resolve().parent
    expected = json.loads((here / f"dual{archives}_metrics.json").read_text())
    lock_path = directory / "locked.json"
    if digest(lock_path) != expected["locked_sha256"]:
        raise ValueError(f"Unexpected validation lock for train{archives}")
    lock = json.loads(lock_path.read_text())
    if lock["training_manifest"] != digest(here / f"dual{archives}.json"):
        raise ValueError("Training manifest mismatch")
    if lock["eval_manifest"] != digest(here / "dual17.json"):
        raise ValueError("Evaluation manifest mismatch")
    names = {
        f"{view}-{seed}"
        for view in ("clinical_es", "clinical_window")
        for seed in (1194, 3407, 8069)
    }
    if set(lock["entries"]) != names:
        raise ValueError("Expected two view combinations and three seeds")
    for name in sorted(names):
        weights = directory / name / "model.safetensors"
        if digest(weights) != lock["entries"][name]["sha256"]:
            raise ValueError(f"Checkpoint mismatch for {name}")
    return len(names)


def smoke_test(directory):
    """Exercise the public scoring path with unequal query and gallery sizes."""
    import torch

    from dual_release import scores

    rng = torch.Generator().manual_seed(1194)

    def sample(*shape):
        return torch.randn(*shape, generator=rng)

    views = {
        k: (sample(2, 2672), sample(2, 27, 1080))
        for k in ("cache", "physical", "window")
    }
    en = sample(3, 1536)
    clinical = sample(3, 4, 2048)
    out = scores(directory, views, en, clinical)
    if (
        out.shape != (2, 3)
        or not torch.isfinite(out).all()
        or out.abs().max() > 1.00001
    ):
        raise ValueError("Unexpected scores")
    one = {k: (x[:1], local[:1]) for k, (x, local) in views.items()}
    single = scores(directory, one, en, clinical)
    torch.testing.assert_close(single, out[:1], rtol=1e-4, atol=2e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Directory containing train15 and train17"
    )
    parser.add_argument(
        "--archives", type=int, nargs="+", choices=(15, 17), default=[15, 17]
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Also score synthetic features on CPU"
    )
    args = parser.parse_args()
    for n in args.archives:
        folder = args.root / f"train{n}"
        count = verify(folder, n)
        print(f"train{n} verified {count} heads and both manifests", flush=True)
        if args.smoke:
            smoke_test(folder)
            print(f"train{n} passed independent scoring checks", flush=True)


if __name__ == "__main__":
    main()
