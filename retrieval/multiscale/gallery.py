"""Compare two fixed checkpoints on nested test galleries without any model selection."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from audit import paired_interval, ranks, summary
from ensemble import inputs
from probe import images, language
from score import scores
from train_search import digest, write


def cohort(path, manifest, base):
    lock = path / "locked.json"
    cfg = json.loads(lock.read_text())
    result = json.loads((path / "test.json").read_text())
    assert result["lock_sha256"] == digest(lock) and cfg["manifest"] == digest(manifest)
    assert cfg["split"] == "patient" and cfg["selection"]["alpha"] == 0
    args = SimpleNamespace(base=base, manifest=manifest, split="patient")
    rows, tr, ids = inputs(args, "test")
    assert len(ids) == result["n"] and len(tr) == cfg["training"]
    return rows, tr, ids, cfg, result


@torch.inference_mode()
def compare(a):
    rows, train, ids, cfg, test = cohort(a.full, a.manifest, a.base)
    _, tr0, ids0, cfg0, test0 = cohort(a.pilot, a.pilot_manifest, a.base)
    assert len(ids) == 1613 and len(ids0) == 875 and set(tr0) <= set(train)
    idx = np.flatnonzero(np.isin(ids, ids0))
    assert [ids[i] for i in idx] == ids0
    outside = np.flatnonzero(~np.isin(ids, ids0))
    patients = [rows[i]["PatientID"] for i in ids0]
    views = cfg["selection"]["scales"]
    assert views == cfg0["selection"]["scales"]
    x = {k: images(a.features / k, ids) for k in views}
    y = language(a.features, "en", ids)
    new = scores(a.full, x, y)
    old = scores(a.pilot, {k: z[idx] for k, z in x.items()}, y[idx])
    out = dict(full_lock=test["lock_sha256"], pilot_lock=test0["lock_sha256"],
               pilot=len(idx), additional=len(outside), full=len(ids))
    for key, s, b in (("i2t", new, old), ("t2i", new.T, old.T)):
        pilot_rank = ranks(b)
        small = ranks(s[idx][:, idx])
        large = ranks(s)
        assert summary(pilot_rank) == test0["direct"][key]
        assert summary(large) == test["direct"][key]
        assert (large[idx] >= small).all()
        out[key] = dict(pilot=summary(pilot_rank), full_on_pilot=summary(small),
                        pilot_queries_full_gallery=summary(large[idx]),
                        added_queries_full_gallery=summary(large[outside]),
                        full=summary(large),
                        model_change_pp=paired_interval(pilot_rank, small, patients),
                        gallery_change_pp=paired_interval(small, large[idx], patients))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path(".."))
    p.add_argument("--features", type=Path, default=Path("features"))
    p.add_argument("--manifest", type=Path, default=Path("full.json"))
    p.add_argument("--pilot-manifest", type=Path, default=Path("../pilot25_archives.json"))
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("gallery.json"))
    args = p.parse_args()
    if args.output.exists() or args.output.suffix != ".json":
        p.error("Choose an unused .json output path")
    write(args.output, compare(args))
