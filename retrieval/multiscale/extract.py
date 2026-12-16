"""Extract frozen SPECTRE representations in native RAS axes. No report data is used here."""

import argparse
import gzip
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import train_search as search
from metrics import split_patients
from prepare import records
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def load_head(path):
    s = torch.load(path, map_location="cpu", weights_only=True)
    assert len(s) == 8
    s = {k: v.cuda().float() for k, v in s.items()}
    w = s["last_layer.weight_g"] * F.normalize(s["last_layer.weight_v"], dim=1)

    def project(x):
        x = x.float()
        for i in (0, 2, 4):
            x = F.linear(x, s[f"layers.{i}.weight"], s[f"layers.{i}.bias"])
            if i != 4:
                x = F.gelu(x)
        return F.normalize(F.linear(x, w))

    return project


def model(weights):
    from spectre import SpectreImageFeatureExtractor

    m = SpectreImageFeatureExtractor.from_pretrained("spectre-large", pretrained=False)
    state = load_file(str(weights / "model.safetensors"))
    m.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    return m.eval().cuda(), load_head(weights / "SigLIP_projection_head_image.pt")


def load_raw(archive, name):
    import nibabel as nib

    with zipfile.ZipFile(archive) as z:
        compressed = z.read(name)
    img = nib.Nifti1Image.from_bytes(gzip.decompress(compressed))
    del compressed
    aff = img.affine.copy()

    def reasonable(a):
        z = np.linalg.norm(a[:3, :3], axis=0)
        return np.all((z >= 0.2) & (z <= 10)) and np.abs(np.linalg.det(a[:3, :3])) > 1e-5

    flag = 0
    if not reasonable(aff):
        q = img.get_qform()
        if reasonable(q):
            aff = q.copy()
            flag = 1
        else:
            if int(img.header["qform_code"]):
                aff = q.copy()
            for ax in range(3):
                length = np.linalg.norm(aff[:3, ax])
                if length > 10 and 0.2 <= length / img.shape[ax] <= 10:
                    aff[:3, ax] /= img.shape[ax]
            flag = 2
    arr = np.asarray(img.dataobj).squeeze()
    assert arr.ndim == 3
    orientation = nib.orientations.io_orientation(aff)
    v = nib.orientations.apply_orientation(arr, orientation)
    spacing = np.linalg.norm(aff[:3, :3], axis=0)[np.argsort(orientation[:, 0])]
    if not reasonable(aff):
        flag = 3
    x = np.ascontiguousarray(v.clip(-1000, 1000), dtype=np.int16)
    assert x.min() < x.max()
    return torch.from_numpy(x), torch.tensor(spacing), flag


def subset(base, ids, manifest):
    lookup = {}
    for name, digest in manifest.items():
        z = base / "data" / name
        receipt = base / "status" / (name + ".verified")
        if receipt.exists():
            assert receipt.read_text().strip() == digest
        else:
            assert search.digest(z) == digest
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.endswith(".nii.gz"):
                    key = Path(n).name
                    assert key not in lookup
                    lookup[key] = (z, n)
    assert set(lookup) <= set(ids)
    return {ids[n]: item for n, item in lookup.items()}


class Series(Dataset):
    def __init__(self, base, chosen, lookup, cached):
        self.base = base
        self.chosen = chosen
        self.lookup = lookup
        self.cached = cached

    def __len__(self):
        return len(self.chosen)

    def __getitem__(self, n):
        i = self.chosen[n]
        if self.cached:
            with np.load(self.base / "cache" / f"{i:04d}.npz", allow_pickle=False) as f:
                v = torch.from_numpy(f["ct"]).permute(2, 1, 0)
            return i, v, torch.ones(3), 0
        return (i, *load_raw(*self.lookup[i]))


def tiles(arr, spacing, flag, scale):
    unit = (128, 128, 64)
    if scale == "physical" and flag != 3:
        mm = [arr.shape[j] * float(spacing[j]) for j in range(3)]
        dims = [round(x / v) for x, v in zip(mm, (0.5, 0.5, 1.0))]
        if not (300 <= dims[0] <= 1100 and 300 <= dims[1] <= 1100 and 90 <= dims[2] <= 700):
            flag = 3
    if scale != "physical" or flag == 3:
        dims = {
            "small": [256, 256, 192],
            "cache": [384, 384, 256],
            "fixed": [512, 512, 256],
            "physical": [512, 512, 256],
        }[scale]
    grid = tuple(max(1, min(6, n // b)) for n, b in zip(dims, unit))
    want = tuple(k * b for k, b in zip(grid, unit))
    x = arr.cuda(non_blocking=True).float().clamp_(-1000, 1000).add_(1000).mul_(0.0005)
    # Center sample at the physical target spacing. Sampling only retained voxels
    # avoids a large intermediate volume for long scans.
    if any(n != w for n, w in zip(dims, want)):
        slices = tuple(
            slice(max(0, (n - w) // 2), max(0, (n - w) // 2) + w) for n, w in zip(dims, want)
        )
    else:
        slices = (slice(None),) * 3
    if list(x.shape) != dims:
        x = F.interpolate(x[None, None], size=dims, mode="trilinear", align_corners=False)[0, 0]
    x = x[slices].contiguous()
    assert tuple(x.shape) == want
    crops = (
        x.reshape(grid[0], 128, grid[1], 128, grid[2], 64)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(-1, 1, 128, 128, 64)
    )
    return crops, grid, flag


@torch.inference_mode()
def extract(a):
    rows = records(a.base / "data/meta_1.zip")
    lookup = subset(
        a.base,
        {Path(r["path"]).name: i for i, r in enumerate(rows)},
        json.loads(a.manifest.read_text()),
    )
    split = split_patients([r["PatientID"] for r in rows])
    dest = a.out / a.scale
    dest.mkdir(exist_ok=True, parents=True)
    indices = [
        int(i)
        for part in [1, 0, 2]
        for i in split[part]
        if i in lookup and (part != 2 or a.include_test)
    ]
    todo = [i for i in indices[a.rank :: a.shards] if not (dest / f"{i:04d}.npz").exists()]
    if a.limit:
        todo = todo[: a.limit]
    print("items", len(todo), a.scale, a.rank, flush=True)
    if not todo:
        return
    ds = Series(a.base, todo, lookup, a.scale in ("cache", "small"))
    it = iter(
        DataLoader(
            ds,
            batch_size=None,
            shuffle=False,
            num_workers=a.workers,
            prefetch_factor=1 if a.workers else None,
        )
    )
    m, project = model(a.weights)
    tic = time.monotonic()
    flags = [0] * 4

    def batch(items):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = m.extract(
                [x[1] for x in items], grid_size=[x[2] for x in items], max_crops_per_forward=96
            )
        feature = torch.stack([torch.cat([v[0], v[1:].mean(0)]) for v in z]).float()
        y = project(feature)
        assert y.shape == (len(items), 512) and torch.isfinite(y).all()
        for (i, _, grid, flag), feat, aligned in zip(items, feature.cpu().numpy(), y.cpu().numpy()):
            tmp = dest / f"{i:04d}.tmp.npz"
            np.savez(tmp, image=aligned, feat=feat, grid=np.array(grid), flag=flag)
            tmp.replace(dest / f"{i:04d}.npz")

    items = []
    count = 0
    num = 0
    for i, v, spacing, flag in it:
        crops, grid, flag = tiles(v, spacing, flag, a.scale)
        items.append((i, crops, grid, flag))
        count += len(crops)
        flags[flag] += 1
        if count >= a.batch or num + len(items) == len(todo):
            batch(items)
            num += len(items)
            items = []
            count = 0
            if num <= 5 or num % 40 <= 2 or num == len(todo):
                print(
                    time.strftime("%T"),
                    num,
                    len(todo),
                    round(num / (time.monotonic() - tic), 2),
                    "CT/s",
                    flags,
                    flush=True,
                )
    print("completed", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--scale", choices=["small", "cache", "physical", "fixed"], default="cache")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--base", type=Path, default=Path(".."))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--manifest", type=Path, default=Path("../pilot25_archives.json"))
    p.add_argument("--out", type=Path, default=Path("features"))
    p.add_argument("--limit", type=int)
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--batch", type=int, default=84)
    p.add_argument("--workers", type=int, default=6)
    extract(p.parse_args())
