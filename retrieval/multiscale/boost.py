"""Train image and report adapters, select on validation and lock before testing."""

import argparse
import os
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from train_search import digest, write

from probe import calibrate, images, key, language, metric, show, splits


class Encoder(nn.Module):
    def __init__(self, size, drop):
        super().__init__()
        self.register_buffer("center", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))
        self.net = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(size, 512, bias=False),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, 512, bias=False),
        )
        nn.init.zeros_(self.net[-1].weight)

    def initialize(self, x, power):
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0).clamp_min(1e-5) ** power)

    def forward(self, x):
        z = (x - self.center) / self.scale
        z = torch.cat([F.normalize(z[:, :512]) * 0.4, F.normalize(z[:, 512:])], 1)
        return F.normalize(x[:, :512] + self.net(z * 8))


class Heads(nn.Module):
    def __init__(self, drop=0.0):
        super().__init__()
        self.image = Encoder(2672, drop)
        self.text = Encoder(1536, drop)


def train(data, rows, tr, valid, seed, mode, drop, power, root, device, epochs, lr):
    n = len(tr)
    xv, en, es = (x[tr] for x in data)
    xval, tval, sval = (x[valid] for x in data)
    torch.manual_seed(seed)
    net = Heads(drop).to(device)
    net.image.initialize(xv, power)
    net.text.initialize({"en": en, "es": es, "both": torch.cat([en, es])}[mode], power)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.08)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    labels = {}
    ids = {
        k: torch.tensor(
            [labels.setdefault(rows[i][k].strip(), len(labels)) for i in tr], device=device
        )
        for k in ("Report_en", "Report")
    }
    best = {}
    trace = []
    for epoch in range(1, epochs + 1):
        net.train()
        for p in torch.randperm(n, device=device).split(256):
            if len(p) < 8:
                continue
            a = net.image(xv[p])
            loss = 0
            for texts, field in [(en, "Report_en"), (es, "Report")]:
                if mode == "en" and texts is es or mode == "es" and texts is en:
                    continue
                b = net.text(texts[p])
                sim = a @ b.T * 38
                idx = ids[field][p]
                pos = idx[:, None].eq(idx[None, :]).float()
                pos = pos / pos.sum(1, keepdim=True)
                pair = (F.cross_entropy(sim, pos) + F.cross_entropy(sim.T, pos)) * 0.5
                anchor = 1.0 - 0.5 * (
                    (a * xv[p, :512]).sum(1).mean() + (b * texts[p, :512]).sum(1).mean()
                )
                loss = loss + pair + 0.75 * anchor
            if mode == "both":
                loss = loss * 0.5
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        sch.step()
        if epoch not in (2, 4, 6, 8, 10, 12, 16, 20, epochs):
            continue
        net.eval()
        with torch.inference_mode():
            vx = net.image(xval)
            for tag, text in [("en", tval), ("es", sval)]:
                if mode not in (tag, "both"):
                    continue
                sim = (vx @ net.text(text).T).cpu()
                res = metric(calibrate(sim, 35))
                entry = dict(
                    epoch=epoch,
                    validation=res,
                    language=tag,
                    mode=mode,
                    train=len(tr),
                    seed=seed,
                    drop=drop,
                    power=power,
                    lr=lr,
                    epochs=epochs,
                )
                trace.append(entry)
                if tag not in best or key(res) > key(best[tag]["validation"]):
                    best[tag] = entry
                    save_file(net.state_dict(), str(root / (tag + ".tmp")))
                    (root / (tag + ".tmp")).replace(root / (tag + ".safetensors"))
    for tag, r in best.items():
        r["sha256"] = digest(root / (tag + ".safetensors"))
        show(root.name + "/" + tag + "/" + str(r["epoch"]), r["validation"])
    write(root / "trace.json", trace)
    write(root / "best.json", best)


def features(a, idx):
    x = [images(a.features / a.scale, idx)] + [language(a.features, l, idx) for l in ["en", "es"]]
    data = []
    for f in x:
        buf = torch.zeros((8069, f.size(1)), device=a.device)
        buf[idx] = f.to(a.device)
        data.append(buf)
    return data


def main(a):
    rows, (train_ids, val, _) = splits(a.base, a.manifest, a.split)
    strict = [
        i
        for i in train_ids
        if Path(rows[i]["path"]).name.startswith(
            rows[i]["PatientID"] + "_" + rows[i]["ReportID"] + "_"
        )
    ]
    data = features(a, train_ids + val)
    for seed in a.seed:
        for recipe, mode, drop, power, lr in [
            ("bi", "both", 0.3, 0.5, 0.00055),
            ("un", "en", 0.3, 0.5, 0.00055),
            ("raw", "both", 0.15, 0.0, 0.00035),
            ("es", "es", 0.3, 0.5, 0.00055),
        ]:
            if recipe not in a.recipe:
                continue
            for filt, tr in [("all", train_ids), ("match", strict)]:
                if filt not in a.filter:
                    continue
                folder = a.out / f"{a.scale}-{recipe}-{filt}-{seed}"
                if (folder / "best.json").is_file():
                    continue
                folder.mkdir(exist_ok=True, parents=True)
                train(data, rows, tr, val, seed, mode, drop, power, folder, a.device, a.epochs, lr)
    print("completed")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path(".."))
    p.add_argument("--manifest", type=Path, default=Path("../pilot25_archives.json"))
    p.add_argument("--features", type=Path, default=Path("features"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scale", default="cache")
    p.add_argument("--device", default="cuda")
    p.add_argument("--split", default="patient", choices=["patient", "row"])
    p.add_argument("--seed", nargs="+", type=int, default=[1194])
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--recipe", nargs="+", default=["bi", "un", "raw", "es"])
    p.add_argument("--filter", nargs="+", default=["all", "match"])
    return p


if __name__ == "__main__":
    os.umask(0o077)
    main(parser().parse_args())
