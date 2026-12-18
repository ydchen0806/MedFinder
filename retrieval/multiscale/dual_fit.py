"""Select checkpoints by direct English validation retrieval only."""

import json

import torch
from probe import metric, show
from safetensors.torch import load_file, save_file
from train_search import digest, write

from dual import DualView, encode
from dual_data import pack


def configurations():
    main = {
        "views": ["cache", "physical"],
        "attend": True,
        "consistency": 1.0,
        "windows": True,
        "power": 0.5,
        "drop": 0.30,
        "prior": 0.75,
        "temperature": 38.0,
        "lr": 0.00055,
        "batch": 256,
        "epochs": 28,
    }
    return {
        "clinical_es": dict(
            main, clinical=True, extra_spanish=True, drop=0.4, prior=1.3, epochs=36
        ),
        "clinical_window": dict(
            main,
            clinical=True,
            views=["cache", "window"],
            extra_spanish=True,
            drop=0.4,
            prior=1.3,
            epochs=36,
        ),
    }


def quality(result):
    # With 787 validation items, R@5 approximates the same fraction as R@10
    # at test time. Balance the two directions with a modest worst-side penalty.
    directions = [
        0.55 * x["R@10"] + 0.35 * x["R@5"] + 10 * x["MRR"] for x in result.values()
    ]
    return sum(directions) / 2 - 0.15 * abs(directions[0] - directions[1])


def fit(root, config, train, val, labels, seed):
    root.mkdir(parents=True, exist_ok=True)
    done = root / "best.json"
    if done.exists():
        entry = json.loads(done.read_text())
        assert entry["config"] == config and entry["seed"] == seed
        assert entry["sha256"] == digest(root / "model.safetensors")
        return entry
    torch.manual_seed(seed)
    device = labels.device
    net = DualView(config).to(device)
    x = pack(train, config)
    y = pack(val, config)
    n_en = int((labels[:, 0] >= 0).sum())
    assert (labels[:n_en, 0] >= 0).all() and (labels[n_en:, 0] < 0).all()
    assert n_en == len(labels) or config["extra_spanish"]
    net.initialize(x, n_en)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config["lr"], weight_decay=0.08)
    epochs = config["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    n = len(labels)
    best = None
    trace = []
    for epoch in range(1, epochs + 1):
        net.train()
        total = torch.zeros((), device=device)
        for idx in torch.randperm(n, device=device).split(config["batch"]):
            if len(idx) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            batch = [v[idx] for v in x]
            loss = net(batch, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += loss.detach() * len(idx)
        scheduler.step()
        if epoch not in (4, 8, 12, 16, 20, 24, 28, 32, 36, epochs):
            continue
        a, b = encode(net, y)
        score = metric((a @ b.T).cpu())
        record = {
            "epoch": epoch,
            "validation": score,
            "quality": quality(score),
            "loss": float(total / n),
        }
        trace.append(record)
        if best is None or record["quality"] > best["quality"]:
            best = record
            tmp = root / "model.tmp"
            save_file(net.state_dict(), str(tmp))
            tmp.replace(root / "model.safetensors")
    show(root.name, best["validation"])
    entry = dict(
        **best,
        config=config,
        seed=seed,
        training=n,
        english_training=n_en,
        sha256=digest(root / "model.safetensors"),
    )
    write(root / "trace.json", trace)
    write(done, entry)
    return entry


@torch.inference_mode()
def predict(root, entry, data):
    path = root / "model.safetensors"
    if digest(path) != entry["sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    net = DualView(entry["config"]).to(data["en"].device)
    net.load_state_dict(load_file(str(path)), strict=True)
    a, b = encode(net, pack(data, entry["config"]))
    return (a @ b.T).cpu()


def direct(root, entries, data):
    return torch.stack(
        [predict(root / name, entry, data) for name, entry in entries.items()]
    ).mean(0)
