"""Fixed patient split; training eligibility is frozen before any fitting."""

import json
from pathlib import Path

import numpy as np
import torch
from metrics import split_patients
from prepare import records
from safetensors.torch import load_file
from train_search import META, digest, filtered_train


def partition(manifest, base=Path(".."), include_extra=False):
    meta = base / "data/meta_1.zip"
    assert digest(meta) == META
    rows = records(meta)
    archives = json.loads(manifest.read_text())
    full = json.loads(Path("full.json").read_text())
    assert len(full) == 40 and archives.items() <= full.items()
    index = base / "data/multiscale_index.json"
    if not index.is_file():
        index = base / "data/index.json"
    idx = json.loads(index.read_text())

    def name(i):
        return Path(rows[i]["path"]).name

    available = {i for i in range(len(rows)) if idx.get(name(i), [None])[0] in archives}
    tr, va, te = [
        list(map(int, part)) for part in split_patients([r["PatientID"] for r in rows])
    ]
    raw_train = tr
    tr = [
        int(i)
        for i in filtered_train(rows, tr, base / "data/BIMCV-R.csv")
        if name(i).startswith(rows[i]["PatientID"] + "_" + rows[i]["ReportID"] + "_")
    ]
    assert [len(tr), len(va), len(te)] == [4321, 787, 1613]
    if include_extra:
        # Only Spanish is eligible for the additional reports with a collapsed translation.
        excluded = set(tr)
        held_out = {name(i).split("_")[0] for i in va + te}
        extra = [
            i
            for i in raw_train
            if i not in excluded
            and name(i).startswith(
                rows[i]["PatientID"] + "_" + rows[i]["ReportID"] + "_"
            )
            and rows[i]["PatientID"] not in held_out
        ]
        assert len(extra) == len({rows[i]["Report"].strip() for i in extra}) == 380
        assert len({rows[i]["Report_en"].strip() for i in extra}) == 1
        tr = tr + extra
    for key in [lambda i: rows[i]["PatientID"], lambda i: name(i).split("_")[0]]:
        assert set(map(key, tr)).isdisjoint(map(key, va + te))
    assert len(available) == {15: 1921, 17: 2398, 40: 8069}[len(archives)]
    return rows, [[i for i in part if i in available] for part in (tr, va, te)]


def text_labels(rows, ids, device):
    groups = {}
    return torch.tensor(
        [
            [
                groups.setdefault((k, rows[i][k].strip()), len(groups))
                for k in ("Report_en", "Report")
            ]
            for i in ids
        ],
        device=device,
    )


def load_data(ids, device, training=False, root=Path("features")):
    data = {}
    views = ["cache", "physical", "window"]

    for key in views:
        glob = torch.empty(len(ids), 2672)
        regions = torch.empty(len(ids), 27, 1080, dtype=torch.float16)
        for pos, i in enumerate(ids):
            with np.load(root / key / f"{i:04d}.npz", allow_pickle=False) as z:
                glob[pos] = torch.from_numpy(np.concatenate([z["image"], z["feat"]]))
                regions[pos] = torch.from_numpy(z["regions"])
        data[key] = glob.to(device)
        data[key + "_regions"] = regions.to(device)
    for tag in ["en", "es"] if training else ["en"]:
        f = load_file(str(root / (tag + ".safetensors")))
        data[tag] = torch.cat([f["text"][ids], f["feat"][ids]], 1).float().to(device)
    t = load_file(str(root / "clinical.safetensors"))["text"][ids].float()
    assert t.shape == (len(ids), 4, 2048)
    data["clinical"] = t.to(device)
    data["bio"] = t[:, :, :512].to(device)
    for x in data.values():
        assert torch.isfinite(x).all()
    return data


def pack(data, cfg):
    a, b = cfg["views"]
    return (
        data[a],
        data[b],
        data[a + "_regions"],
        data[b + "_regions"],
        data["en"],
        data.get("es"),
        data["clinical" if cfg.get("clinical") else "bio"],
    )
