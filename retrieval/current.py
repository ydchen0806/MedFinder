"""MedFinder dual-view ViT-Base training and fixed-gallery evaluation."""

import argparse
import json
import os
import random
import time
from pathlib import Path

import medfinder as mf
import numpy as np
import torch
import train_search as ts
from metrics import selection
from pilot25 import batches, materialize
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def groups(a):
    manifest = a.output / "snapshot.json"
    rows = mf.records(a.meta)
    assert ts.digest(a.meta) == ts.META
    if a.action == "snapshot":
        ids = sorted(int(p.stem) for p in a.cache.glob("[0-9][0-9][0-9][0-9].npz"))
        assert len(ids) > 0 and ids[-1] < len(rows)
        a.output.mkdir(exist_ok=False, parents=True)
        ts.write(manifest, ids)
    ids = json.loads(manifest.read_text())
    keep = set(ids)
    assert len(keep) == len(ids)
    raw = [[int(i) for i in g if i in keep] for g in mf.make_splits(rows, "patient")]
    assert sum(map(len, raw)) == len(ids)
    subject = lambda i: Path(rows[i]["path"]).name.split("_")[0]
    forbidden = {subject(i) for i in raw[1] + raw[2]}
    train = [i for i in raw[0] if subject(i) not in forbidden]
    assert {rows[i]["PatientID"] for i in train}.isdisjoint(
        rows[i]["PatientID"] for i in raw[1] + raw[2]
    )
    if a.action == "strict":
        train = [
            i
            for i in ts.filtered_train(rows, np.asarray(train), a.meta.with_name("BIMCV-R.csv"))
            if Path(rows[i]["path"]).name.startswith(
                rows[i]["PatientID"] + "_" + rows[i]["ReportID"] + "_"
            )
        ]
    spec = dict(
        snapshot_sha256=ts.digest(manifest),
        source_sha256=ts.digest(mf.__file__),
        runner_sha256=ts.digest(__file__),
        text_revision=ts.biomed.REVISION,
        meta_sha256=ts.META,
        n=len(ids),
        sizes=list(map(len, raw)),
        eligible=len(train),
        batch=32,
        epochs=a.epochs,
        seed=1194,
    )
    print("Cohort", len(ids), spec["sizes"], "eligible train", len(train), flush=True)
    return spec, train, raw[1], raw[2]


def main(a):
    spec, tr, val, te = groups(a)
    if a.action == "snapshot":
        return
    with safe_open(a.text, framework="pt") as f:
        assert (
            f.metadata()["meta_sha256"] == ts.META
            and f.metadata()["revision"] == ts.biomed.REVISION
        )
        texts = f.get_tensor("text")
    assert texts.shape == (8069, 4, 512) and torch.isfinite(texts).all()
    a.device = torch.device("cuda")
    a.resident = True
    a.workers = 7
    torch.manual_seed(1194)
    np.random.seed(1194)
    random.seed(1194)
    net = mf.MedFinder("base")
    if a.action in ("lock", "test"):
        root = a.output
        lock = root / "locked.json"
        if a.action == "lock":
            assert not lock.exists()
            configs = [
                json.loads((root / k / "completed.json").read_text())
                for k in ["scratch", "warm", "strict"]
            ]
            assert all(all(c[k] == v for k, v in spec.items() if k != "eligible") for c in configs)
            chosen = max(configs, key=lambda c: selection(c["validation"]))
            ts.write(lock, chosen)
            print("locked", chosen["trial"], chosen["epoch"], flush=True)
            return
        cfg = json.loads(lock.read_text())
        assert all(cfg[k] == v for k, v in spec.items() if k != "eligible")
        path = root / cfg["trial"] / "model.safetensors"
        assert ts.digest(path) == cfg["sha256"]
        net.load_state_dict(load_file(str(path)), strict=True)
        net.cuda()

        def evaluate(ids):
            return mf.evaluate(net, batches(materialize(a, ids, texts), a.device), a.device)

        assert evaluate(val) == cfg["validation"]
        res = evaluate(te)
        out = root / "test.json"
        if out.exists():
            assert res == json.loads(out.read_text())
        else:
            ts.write(out, res)
        print(json.dumps(res), flush=True)
        return
    folder = a.output / a.action
    folder.mkdir(exist_ok=False)
    if a.action != "scratch":
        ts.initialize(net, a.weights)
    net.cuda()
    valdata = materialize(a, val, texts)
    x, t = materialize(a, tr, texts)
    trunk, heads = [], []
    for name, param in net.named_parameters():
        (heads if name.startswith(("image_proj.", "text_proj.", "logit_scale")) else trunk).append(
            param
        )
    lr = 1e-4 if a.action == "scratch" else 1e-5
    opt = torch.optim.AdamW(
        [dict(params=trunk, lr=lr), dict(params=heads, lr=1e-4)], weight_decay=0.05
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    order = torch.Generator().manual_seed(1194)
    best = -1
    for epoch in range(1, a.epochs + 1):
        start = time.monotonic()
        net.train()
        losses = []
        for pick in torch.randperm(len(tr), generator=order).split(32):
            if len(pick) < 2:
                continue
            idx = pick.to(a.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net(x.index_select(0, idx), t.index_select(0, idx))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        sched.step()
        result = mf.evaluate(net, batches(valdata, a.device), a.device)
        row = dict(epoch=epoch, loss=float(np.mean(losses)), validation=result)
        with (folder / "history.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        score = selection(result)
        print(
            time.strftime("%T"),
            a.action,
            epoch,
            round(score, 6),
            [round(s["R@10"], 2) for s in result.values()],
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if score > best:
            best = score
            tmp = folder / "temp.safetensors"
            save_file(net.state_dict(), str(tmp))
            tmp.replace(folder / "model.safetensors")
            cfg = dict(**spec, **row, trial=a.action, lr=lr, projection_lr=1e-4)
            ts.write(folder / "best.json", cfg)
    cfg["sha256"] = ts.digest(folder / "model.safetensors")
    ts.write(folder / "completed.json", cfg)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["snapshot", "scratch", "warm", "strict", "lock", "test"])
    for name in ("meta", "cache", "text", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--epochs", type=int, default=16)
    main(p.parse_args())
