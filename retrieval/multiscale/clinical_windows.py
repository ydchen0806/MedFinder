"""MedFinder 100-word report sampling with frozen BiomedCLIP token pooling."""

import argparse
import random
from pathlib import Path

import torch
from biomed import FrozenText, windows
from prepare import records
from safetensors.torch import save_file
from train_search import META, digest


@torch.inference_mode()
def run(weights):
    meta = Path("../data/meta_1.zip")
    assert digest(meta) == META
    rng = random.Random(1194)
    words = [w for row in records(meta) for w in windows(row["Report_en"], rng)]
    unique = sorted(set(words), key=lambda t: (len(t), t))
    model = FrozenText(weights).cuda().eval()
    chunks = []
    for i in range(0, len(unique), 64):
        tok = model.tokenizer.encode_batch(unique[i : i + 64])
        ids = torch.tensor([s.ids for s in tok], device="cuda")
        mask = torch.tensor([s.attention_mask for s in tok], device="cuda")
        hidden = model.transformer(
            input_ids=ids, attention_mask=mask
        ).last_hidden_state.float()
        cls = hidden[:, 0]
        # Exclude CLS, SEP and pads from the mean.
        j = torch.arange(hidden.size(1), device="cuda")[None, :]
        keep = (j > 0) & (j < mask.sum(1, keepdim=True) - 1)
        avg = (keep[:, :, None] * hidden).sum(1) / keep.sum(1, keepdim=True).clamp_min(
            1
        )
        chunks.append(torch.cat([model.proj(cls), cls, avg], 1).cpu())
    lookup = dict(zip(unique, torch.cat(chunks)))
    features = torch.stack([lookup[s] for s in words]).view(-1, 4, 2048)
    assert features.shape == (8069, 4, 2048) and torch.isfinite(features).all()
    dest = Path("features/clinical.safetensors")
    save_file(
        {"text": features},
        str(dest.with_suffix(".tmp")),
        metadata={"meta_sha256": META},
    )
    dest.with_suffix(".tmp").replace(dest)
    print("Done", features.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=None)
    run(parser.parse_args().weights)
