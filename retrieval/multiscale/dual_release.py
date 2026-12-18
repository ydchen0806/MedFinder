"""Train, lock, and evaluate MedFinder with two views and clinical text features."""

import argparse
import json
import os
from pathlib import Path

import torch
from audit import summary
from ensemble import bootstrap
from metrics import split_patients
from probe import language, metric
from safetensors.torch import load_file
from train_search import digest, write

from dual import DualView
from dual_data import load_data, partition, text_labels
from dual_fit import configurations, direct, fit


def manifests(size):
    root = Path(__file__).resolve().parent
    return root / ("full.json" if size == 40 else f"dual{size}.json"), root / (
        "full.json" if size == 40 else "dual17.json"
    )


def train(size, out, device):
    manifest, test_manifest = manifests(size)
    rows, (ids, va, _) = partition(manifest, include_extra=True)
    en_ids = partition(manifest)[1][0]
    assert ids[: len(en_ids)] == en_ids
    print(
        "English, all training, validation", len(en_ids), len(ids), len(va), flush=True
    )
    x = load_data(ids, device, training=True)
    y = load_data(va, device)
    labels = text_labels(rows, ids, device)
    labels[len(en_ids) :, 0] = -1
    for key in ["en", "bio", "clinical"]:
        x[key][len(en_ids) :].zero_()
    entries = {}
    for name, cfg in configurations().items():
        for seed in [1194, 3407, 8069]:
            key = f"{name}-{seed}"
            entries[key] = fit(out / key, cfg, x, y, labels, seed)
    result = metric(direct(out, entries, y))
    write(
        out / "locked.json",
        {
            "entries": entries,
            "training_manifest": digest(manifest),
            "eval_manifest": digest(test_manifest),
            "validation_count": len(va),
            "val": {"validation": result},
            "method": "mean of six direct cosine matrices",
        },
    )


@torch.inference_mode()
def scores(release, views, en, clinical):
    """Score M CTs and N English reports. No patient information or gallery normalization."""
    parts = []
    for name, entry in json.loads((release / "locked.json").read_text())[
        "entries"
    ].items():
        p = release / name / "model.safetensors"
        if digest(p) != entry["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        net = DualView(entry["config"]).to(en.device).eval()
        net.load_state_dict(load_file(str(p)))
        a, b = (views[k] for k in entry["config"]["views"])
        x = torch.cat(
            [
                net.encode_image(*batch)[0]
                for batch in zip(*(v.split(256) for v in [a[0], b[0], a[1], b[1]]))
            ]
        )
        y = torch.cat(
            [net.encode_text(t, w) for t, w in zip(en.split(256), clinical.split(256))]
        )
        parts.append((x @ y.T).cpu())
    return torch.stack(parts).mean(0)


def evaluate(size, out, device):
    train_manifest, manifest = manifests(size)
    lock = json.loads((out / "locked.json").read_text())
    assert (
        digest(train_manifest) == lock["training_manifest"]
        and digest(manifest) == lock["eval_manifest"]
    )
    rows, (_, _, ids) = partition(manifest)
    held = list(map(int, split_patients([row["PatientID"] for row in rows])[2]))
    assert len(held) == 1613 and len(ids) == (1613 if size == 40 else 467)
    data = load_data(ids, device)
    assert "es" not in data
    views = {
        k: (data[k], data[k + "_regions"]) for k in ["cache", "physical", "window"]
    }
    s = scores(out, views, data["en"], data["clinical"])
    check = direct(out, lock["entries"], data)
    torch.testing.assert_close(s, check)
    assert metric(s) == metric(check)
    en = language(Path("features"), "en", held).to(device)
    clinical = (
        load_file("features/clinical.safetensors")["text"][held].float().to(device)
    )
    all_scores = scores(out, views, en, clinical)
    targets = torch.tensor([held.index(i) for i in ids])
    torch.testing.assert_close(all_scores[:, targets], s, atol=1e-5, rtol=1e-5)
    ranks = (
        all_scores.argsort(dim=1, descending=True, stable=True) == targets[:, None]
    ).long().argmax(1) + 1
    patients = [rows[i]["PatientID"] for i in ids]
    report = {
        "train_archives": size,
        "test_archives": 40 if size == 40 else 17,
        "n": len(ids),
        "n_patients": len(set(patients)),
        "direct": metric(s),
        "intervals": bootstrap(s, patients),
        "full_report_gallery": {
            "ct_queries": len(ids),
            "reports": len(held),
            "i2t": summary(ranks.numpy()),
        },
        "locked_sha256": digest(out / "locked.json"),
    }
    print(json.dumps(report), flush=True)
    write(out / "metrics.json", report)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["train", "evaluate"])
    p.add_argument("--archives", type=int, choices=[15, 17, 40], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.action == "train":
        if (a.out / "locked.json").exists():
            raise FileExistsError("Choose a fresh training directory")
        train(a.archives, a.out, a.device)
    else:
        evaluate(a.archives, a.out, a.device)
