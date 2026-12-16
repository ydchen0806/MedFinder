"""Select an English retrieval model on validation. Test a read-only selection."""

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from train_search import digest, write

from boost import Heads
from probe import calibrate, images, key, language, metric, show, splits


def inputs(a, part):
    rows, (train, val, test) = splits(a.base, a.manifest, a.split)
    stem = lambda i: Path(rows[i]["path"]).name
    tr = [
        i
        for i in train
        if stem(i).startswith(rows[i]["PatientID"] + "_" + rows[i]["ReportID"] + "_")
    ]
    if a.split == "patient":
        for fn in (lambda i: rows[i]["PatientID"], lambda i: stem(i).split("_")[0]):
            assert not set(map(fn, tr)).intersection(map(fn, val + test))
    return rows, tr, val if part == "validation" else test


@torch.inference_mode()
def component(weights, x, y, n):
    model = Heads()
    model.load_state_dict(load_file(str(weights)), strict=True)
    model.eval()
    i, t = model.image(x), model.text(y)
    assert torch.isfinite(i).all() and torch.isfinite(t).all()
    raw = i[n:] @ t[n:].T
    bias = i[n:] @ t[:n].mean(0)[:, None] + i[:n].mean(0)[None, :] @ t[n:].T
    return torch.stack([raw, bias])


def scan(a):
    assert not a.lock.exists()
    rows, tr, val = inputs(a, "validation")
    ids = tr + val
    y = language(a.features, "en", ids)
    stack = {}
    meta = {}
    trials = []
    for scale in a.scales:
        x = images(a.features / scale, ids)
        for recipe in a.recipes:
            pool = []
            for seed in a.seeds:
                name = f"{scale}-{recipe}-match-{seed}"
                p = a.out / name
                info = json.loads((p / "best.json").read_text())["en"]
                weights = p / "en.safetensors"
                assert digest(weights) == info["sha256"] and info["train"] == len(tr)
                pool.append(component(weights, x, y, len(tr)))
                meta[name] = info
            stack[scale, recipe] = torch.stack(pool).mean(0)
            show(scale + "/" + recipe, metric(stack[scale, recipe][0]))
    best = None
    for count in range(1, len(a.scales) + 1):
        for scales in itertools.combinations(a.scales, count):
            for recipes in [[r] for r in a.recipes] + [a.recipes]:
                if len(scales) * len(recipes) > 4:
                    continue
                group = [(s, r) for s in scales for r in recipes]
                raw, bias = torch.stack([stack[k] for k in group]).mean(0)
                for alpha in (0.0, 0.5, 1.0):
                    val_res = metric(raw - alpha * bias)
                    trial = dict(scales=scales, recipes=recipes, alpha=alpha, validation=val_res)
                    trials.append(trial)
                    if best is None or key(val_res) > key(best["validation"]):
                        best = trial
                        score = raw - alpha * bias
    show("selected " + str((best["scales"], best["recipes"], best["alpha"])), best["validation"])
    cal = {str(k): metric(calibrate(score, k)) for k in (15, 35, 60)}
    temp = max(cal, key=lambda k: key(cal[k]))
    show("batch calibration " + temp, cal[temp])
    names = [
        f"{s}-{r}-match-{seed}" for s in best["scales"] for r in best["recipes"] for seed in a.seeds
    ]
    report = dict(
        split=a.split,
        manifest=digest(a.manifest),
        training=len(tr),
        validation_count=len(val),
        seeds=a.seeds,
        selection=best,
        models={k: meta[k] for k in names},
        temperature=int(temp),
        batch_validation=cal[temp],
    )
    write(a.lock.with_name("sweep.json"), dict(candidates=trials, calibration=cal))
    write(a.lock, report)


def run(a, which):
    config = json.loads(a.lock.read_text())
    assert config["split"] == a.split and config["manifest"] == digest(a.manifest)
    rows, tr, ids = inputs(a, which)
    cfg = config["selection"]
    y = language(a.features, "en", tr + ids)
    scores = []
    for s in cfg["scales"]:
        x = images(a.features / s, tr + ids)
        for r in cfg["recipes"]:
            group = []
            for seed in config["seeds"]:
                name = f"{s}-{r}-match-{seed}"
                weights = a.out / name / "en.safetensors"
                assert digest(weights) == config["models"][name]["sha256"]
                group.append(component(weights, x, y, len(tr)))
            scores.append(torch.stack(group).mean(0))
    raw, bias = torch.stack(scores).mean(0)
    score = raw - cfg["alpha"] * bias
    calibrated = calibrate(score, config["temperature"])
    direct = metric(score)
    batch = metric(calibrated)
    show(which + " independent", direct)
    show(which + " batch", batch)
    if which == "validation":
        assert direct == cfg["validation"] and batch == config["batch_validation"]
        return
    stats = dict(n=len(ids), direct=direct, batch=batch, lock_sha256=digest(a.lock))
    if a.split == "patient":
        stats["intervals"] = bootstrap(score, [rows[i]["PatientID"] for i in ids])
    dest = a.lock.with_name("test.json")
    if dest.exists():
        assert stats == json.loads(dest.read_text())
        print("Verified reload")
    else:
        write(dest, stats)


def bootstrap(score, pid):
    group, idx = np.unique(pid, return_inverse=True)
    rng = np.random.default_rng(1194)
    draws = rng.integers(0, len(group), (3000, len(group)))
    total = np.bincount(idx)[draws].sum(1)
    out = {}
    for d, s in [("i2t", score), ("t2i", score.T)]:
        order = np.argsort(-s.numpy(), axis=1, kind="stable")
        hit = (order[:, :10] == np.arange(len(pid))[:, None]).any(1)
        rate = np.bincount(idx, weights=hit)[draws].sum(1) * 100 / total
        out[d] = np.quantile(rate, [0.025, 0.975]).tolist()
    return dict(n_patients=len(group), direct_R10=out)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["select", "validate", "test"])
    p.add_argument("--base", type=Path, default=Path(".."))
    p.add_argument("--manifest", type=Path, default=Path("../pilot25_archives.json"))
    p.add_argument("--features", type=Path, default=Path("features"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="patient", choices=["patient", "row"])
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--scales", nargs="+", default=["cache", "physical", "small"])
    p.add_argument("--recipes", nargs="+", default=["bi", "raw"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1194, 3407, 8069])
    a = p.parse_args()
    if a.action == "select":
        scan(a)
    else:
        run(a, "validation")
        if a.action == "test":
            run(a, "test")
