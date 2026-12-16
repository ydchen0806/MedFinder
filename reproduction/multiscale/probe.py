"""Fixed-gallery, label-free score calibration. Selection uses validation queries only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from metrics import ranking, selection, split_patients
from prepare import records
from safetensors.torch import load_file
from train_search import META, digest, filtered_train, write


def splits(base, manifest, which="patient"):
    assert digest(base / "data/meta_1.zip") == META
    rows = records(base / "data/meta_1.zip")
    path = base / "data/multiscale_index.json"
    if not path.exists():
        path = base / "data/index.json"
    idx = json.loads(path.read_text())
    archives = json.loads(manifest.read_text())
    pairs = {i for i, r in enumerate(rows) if idx.get(Path(r["path"]).name, [None])[0] in archives}
    raw = (
        split_patients([r["PatientID"] for r in rows])
        if which == "patient"
        else np.split(np.arange(len(rows)), [int(0.7 * len(rows)), int(0.8 * len(rows))])
    )
    order = [[int(i) for i in g if i in pairs] for g in raw]
    assert sum(map(len, order)) == len(pairs) == {25: 4371, 40: 8069}[len(archives)]
    if which == "patient":
        groups = [set(rows[i]["PatientID"] for i in g) for g in order]
        assert len(set.union(*groups)) == sum(map(len, groups))
    order[0] = filtered_train(rows, order[0], base / "data/BIMCV-R.csv").tolist()
    if len(archives) == 25 and which == "patient":
        assert list(map(len, order)) == [2839, 452, 875]
    return rows, order


def images(folder, ids):
    outputs = []
    for i in ids:
        with np.load(folder / f"{i:04d}.npz", allow_pickle=False) as f:
            outputs.append(np.concatenate([f["image"], f["feat"]]))
    a = torch.from_numpy(np.stack(outputs)).float()
    assert a.shape == (len(ids), 2672) and torch.isfinite(a).all()
    return a


def language(folder, mode, ids):
    f = load_file(str(folder / (mode + ".safetensors")))
    t = torch.cat([f["text"][ids], f["feat"][ids]], 1).float()
    assert t.shape == (len(ids), 1536) and torch.isfinite(t).all()
    return t


def metric(s):
    return {"i2t": ranking(s), "t2i": ranking(s.T)}


def key(v):
    return (sum(k["R@10"] for k in v.values()) / 2, selection(v))


def calibrate(s, temp, steps=10):
    # Estimate additive row/column offsets using the unlabeled gallery.
    if temp == 0:
        return s
    z = s.float() * temp
    for _ in range(steps):
        z = z - z.logsumexp(1, keepdim=True)
        z = z - z.logsumexp(0, keepdim=True)
    return z / temp


def show(name, score):
    print(
        name,
        "R10",
        *[round(score[d]["R@10"], 3) for d in ["i2t", "t2i"]],
        "R1",
        *[round(score[d]["R@1"], 3) for d in ["i2t", "t2i"]],
        "MRR",
        round(selection(score), 5),
        flush=True,
    )


def basic(a):
    rows, (tr, val, _) = splits(a.base, a.manifest)
    report = {}
    stack = {}
    for scale in a.scales:
        f = images(a.features / scale, val)
        im = F.normalize(f[:, :512])
        for mode in a.languages:
            txt = F.normalize(language(a.features, mode, val)[:, :512])
            stack[scale + "/" + mode] = im @ txt.T
    if len(a.scales) > 1:
        stack["combined/en"] = torch.stack([stack[s + "/en"] for s in a.scales]).mean(0)
    for k, s in stack.items():
        for temp in [0, 15, 40, 80]:
            v = metric(calibrate(s, temp))
            name = f"{k}/{temp}"
            report[name] = v
            show(name, v)
    write(a.output, report)
    print("best validation", max(report, key=lambda k: key(report[k])))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path(".."))
    p.add_argument("--manifest", type=Path, default=Path("../pilot25_archives.json"))
    p.add_argument("--features", type=Path, default=Path("features"))
    p.add_argument("--languages", nargs="+", default=["en", "es"])
    p.add_argument("--scales", nargs="+", default=["physical", "cache"])
    p.add_argument("--output", type=Path, default=Path("zero.json"))
    basic(p.parse_args())
