"""Retrieve with saved heads. Queries and galleries can have unequal lengths."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from train_search import digest

from boost import Heads


@torch.inference_mode()
def scores(release, ct, reports, reference=None):
    """ct maps scale to [M,2672]. reports is [N,1536]. Return [M,N] direct scores.
    When alpha is nonzero, pass (training_ct,training_reports) as reference.
    """
    release = Path(release)
    lock = json.loads((release / "locked.json").read_text())
    config = lock["selection"]
    alpha = config["alpha"]
    if alpha and reference is None:
        raise ValueError("This configuration requires training-set means")
    groups = []
    for scale in config["scales"]:
        for recipe in config["recipes"]:
            values = []
            for seed in lock["seeds"]:
                name = f"{scale}-{recipe}-match-{seed}"
                path = release / name / "en.safetensors"
                if digest(path) != lock["models"][name]["sha256"]:
                    raise ValueError("Bad weights")
                net = Heads().eval()
                net.load_state_dict(load_file(str(path)), strict=True)
                x = net.image(ct[scale].cpu().float())
                t = net.text(reports.cpu().float())
                value = x @ t.T
                if alpha:
                    u = net.image(reference[0][scale].cpu().float()).mean(0)
                    v = net.text(reference[1].cpu().float()).mean(0)
                    value = value - alpha * (x @ v[:, None] + u[None, :] @ t.T)
                values.append(value)
            groups.append(torch.stack(values).mean(0))
    return torch.stack(groups).mean(0)
