"""Verify a locked MedFinder release and compare frozen projections on the same gallery."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from ensemble import inputs
from probe import images, language
from score import scores
from train_search import digest, write


def ranks(matrix):
    """Count higher scores and earlier ties without sorting the gallery."""
    s = matrix.detach().cpu().numpy()
    if s.ndim != 2 or not len(s) or s.shape[0] != s.shape[1] or not np.isfinite(s).all():
        raise ValueError("Expected one finite square matrix")
    target = np.diag(s)[:, None]
    order = np.arange(len(s))
    earlier = order[None, :] < order[:, None]
    return 1 + (s > target).sum(axis=1) + ((s == target) & earlier).sum(axis=1)


def summary(rank):
    recall = {f"R@{k}": 100 * float(np.mean(rank <= k)) for k in (1, 5, 10)}
    return dict(recall, MRR=float(np.mean(1 / rank)), MdR=float(np.median(rank)), MnR=float(rank.mean()))


def paired_interval(base, fitted, patients):
    """Resample patients jointly while keeping every candidate in the gallery."""
    _, group = np.unique(patients, return_inverse=True)
    sizes = np.bincount(group)
    change = np.bincount(group, weights=(fitted <= 10).astype(float) - (base <= 10))
    rng = np.random.default_rng(1194)
    draws = rng.integers(0, len(sizes), (3000, len(sizes)))
    values = 100 * change[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(delta=100 * float(change.sum()) / len(group),
                ci95=np.quantile(values, (0.025, 0.975)).tolist())


@torch.inference_mode()
def audit(a):
    lock_path = a.release / "locked.json"
    lock = json.loads(lock_path.read_text())
    result = json.loads((a.release / "test.json").read_text())
    assert digest(lock_path) == result["lock_sha256"]
    assert lock["split"] == a.split == "patient" and digest(a.manifest) == lock["manifest"]
    rows, tr, ids = inputs(a, "test")
    _, _, val = inputs(a, "validation")
    assert [len(tr), len(val), len(ids)] == [lock["training"], lock["validation_count"], result["n"]]
    patients = [rows[i]["PatientID"] for i in ids]
    assert len(set(patients)) == result["intervals"]["n_patients"]
    counts = Counter(rows[i]["Report_en"] for i in ids)
    unique = np.array([counts[rows[i]["Report_en"]] == 1 for i in ids])
    assert unique.any()
    view = lock["selection"]
    y = language(a.features, "en", ids)
    x = {k: images(a.features / k, ids) for k in view["scales"]}
    ref = None
    if view["alpha"]:
        ref = ({k: images(a.features / k, tr) for k in x}, language(a.features, "en", tr))
    direct = scores(a.release, x, y, ref)
    baseline = torch.stack([normalize(z[:, :512]) @ normalize(y[:, :512]).T for z in x.values()]).mean(0)
    output = dict(lock_sha256=result["lock_sha256"], gallery=len(ids), patients=len(set(patients)),
                  distinct_reports=len(counts), singleton_queries=int(unique.sum()), scales=view["scales"])
    for key, frozen, learned in (("i2t", baseline, direct), ("t2i", baseline.T, direct.T)):
        b, m = ranks(frozen), ranks(learned)
        measured = summary(m)
        for metric, ref_value in result["direct"][key].items():
            if not np.isclose(measured[metric], ref_value, atol=1e-10, rtol=0):
                raise ValueError(f"Release score mismatch in {key} {metric}: {measured[metric]} vs {ref_value}")
        output[key] = dict(frozen=summary(b), direct=measured,
                           paired_R10_pp=paired_interval(b, m, patients),
                           hits={str(k): int((m <= k).sum()) for k in (1, 5, 10)},
                           singleton_queries=summary(m[unique]))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(".."))
    parser.add_argument("--manifest", type=Path, default=Path("full.json"))
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("audit.json"))
    parser.set_defaults(split="patient")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".json":
        parser.error("Choose an unused .json output path")
    report = audit(args)
    write(args.output, report)
    print(json.dumps(report, indent=2))
