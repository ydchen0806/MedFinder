"""Extract frozen CT representations in native RAS axes. No report data is used here."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from metrics import split_patients
from prepare import records
from torch.nn import functional as F
from torch.utils.data import DataLoader

from extract import Series, model, subset
from extract import tiles as image_tiles


def regions(feature, grid):
    """Pool contextualized crop tokens into a common 3-D grid, retaining RAS order."""
    assert feature.shape == (1 + int(np.prod(grid)), 1080)
    x = feature[1:].float().T.reshape(1, 1080, *grid)
    return F.adaptive_avg_pool3d(x, (3, 3, 3)).reshape(1080, 27).T.contiguous()


def augment_ct(v, seed):
    """Small in-plane shifts with air padding and independent acquisition noise."""
    g = torch.Generator(device=v.device).manual_seed(seed)
    dy, dx = torch.randint(-3, 4, (2,), generator=g, device=v.device).tolist()
    a = F.pad(v.float(), (0, 0, 3, 3, 3, 3), value=-1000.0)
    a = a[3 + dy : 3 + dy + v.shape[0], 3 + dx : 3 + dx + v.shape[1]]
    return a + torch.randn(a.shape, generator=g, device=v.device) * 20.0


def tiles(arr, spacing, flag, scale):
    if scale == "window":
        # A monotone HU transform increases soft-tissue contrast while retaining lung detail.
        x = arr.cuda(non_blocking=True).float().clamp_(-1000, 1000)
        arr = x * 0.70 + (x - 40).clamp(-200, 200) * 1.50
        scale = "fixed"
    return image_tiles(arr, spacing, flag, scale)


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
    todo = [
        i for i in indices[a.rank :: a.shards] if not (dest / f"{i:04d}.npz").exists()
    ]
    if a.scale == "augment":
        assert not a.include_test
        from dual_data import partition

        train = set(partition(a.manifest, a.base, include_extra=True)[1][0])
        todo = [i for i in todo if i in train]
    if a.limit:
        todo = todo[: a.limit]
    print("items", len(todo), a.scale, a.rank, flush=True)
    if not todo:
        return
    ds = Series(a.base, todo, lookup, a.scale in ("cache", "small", "augment"))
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
                [x[1] for x in items],
                grid_size=[x[2] for x in items],
                max_crops_per_forward=96,
            )
        feature = torch.stack([torch.cat([v[0], v[1:].mean(0)]) for v in z]).float()
        y = project(feature)
        assert y.shape == (len(items), 512) and torch.isfinite(y).all()
        local = {}
        if a.regions:
            local = (
                torch.stack([regions(v, item[2]) for item, v in zip(items, z)])
                .half()
                .cpu()
                .numpy()
            )
            assert np.isfinite(local).all()
        for j, ((i, _, grid, flag), feat, aligned) in enumerate(
            zip(items, feature.cpu().numpy(), y.cpu().numpy())
        ):
            tmp = dest / f"{i:04d}.tmp.npz"
            extra = {"regions": local[j]} if a.regions else {}
            np.savez(
                tmp, image=aligned, feat=feat, grid=np.array(grid), flag=flag, **extra
            )
            tmp.replace(dest / f"{i:04d}.npz")

    items = []
    count = 0
    num = 0
    for i, v, spacing, flag in it:
        if a.scale == "augment":
            v = augment_ct(v, 1194 + int(i))
            crops, grid, flag = tiles(v, spacing, flag, "cache")
        else:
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
    p.add_argument(
        "--scale", choices=["cache", "physical", "window", "augment"], default="cache"
    )
    p.set_defaults(regions=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--base", type=Path, default=Path(".."))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--manifest", type=Path, default=Path("dual17.json"))
    p.add_argument("--out", type=Path, default=Path("features"))
    p.add_argument("--limit", type=int)
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--batch", type=int, default=84)
    p.add_argument("--workers", type=int, default=6)
    extract(p.parse_args())
