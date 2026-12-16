"""Extract full report embeddings, without record identifiers."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import train_search as search
from prepare import records
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import Qwen3Config, Qwen3Model

from extract import load_head


def load(w, config):
    path = w / "spectre_qwen3_embedding_0.6B_lora.pt"
    assert search.digest(path) == "c6779105c95deed2c0e19a2486a542e6de000a16b87e48e162a0e355c299b87d"
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    modules = [k[:-7] for k in state if k.endswith(".lora_A")]
    assert len(modules) == 112
    for k in modules:
        a = state.pop(k + ".lora_A")
        b = state.pop(k + ".lora_B")
        assert a.size(0) == b.size(1) == 16
        state[k + ".weight"] = state[k + ".weight"] + (b @ a) * (64 / 16)
    cfg = Qwen3Config.from_dict(json.loads(config.read_text()))
    cfg.use_cache = False
    cfg._attn_implementation = "sdpa"
    net = Qwen3Model(cfg)
    net.load_state_dict(state, strict=True)
    projector = load_head(w / "SigLIP_projection_head_text.pt")
    tok = Tokenizer.from_file(str(w / "tokenizer.json"))
    tok.enable_truncation(max_length=1024)
    tok.enable_padding(pad_id=151643, pad_token="<|endoftext|>", direction="right")
    return net.eval().to("cuda", dtype=torch.bfloat16), projector, tok


@torch.inference_mode()
def encode(encoder, strings):
    net, head, tok = encoder
    keys = sorted(set(strings), key=lambda x: (len(x), x))
    mapped = {}
    tic = time.time()
    for start in range(0, len(keys), 32):
        sent = keys[start : start + 32]
        tk = tok.encode_batch(sent)
        ids = torch.tensor([t.ids for t in tk], device="cuda")
        mask = torch.tensor([t.attention_mask for t in tk], device="cuda")
        out = net(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        vec = out[torch.arange(len(sent), device="cuda"), mask.sum(1) - 1].float()
        proj = head(vec)
        assert torch.isfinite(proj).all()
        mapped.update(zip(sent, torch.cat((proj, vec), dim=1).cpu().unbind()))
        if start % 1600 == 0:
            print(start, len(keys), round(time.time() - tic, 2), flush=True)
    allvec = torch.stack([mapped[s] for s in strings])
    return dict(text=allvec[:, :512].contiguous(), feat=allvec[:, 512:].contiguous())


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--config", type=Path, default=Path("vendor/q/config.json"))
    p.add_argument("--meta", type=Path, default=Path("../data/meta_1.zip"))
    p.add_argument("--out", type=Path, default=Path("features"))
    p.add_argument("--modes", nargs="+", default=["en", "es"])
    a = p.parse_args()
    assert search.digest(a.meta) == search.META
    rows = records(a.meta)
    enc = load(a.weights, a.config)
    for mode in a.modes:
        path = a.out / (mode + ".safetensors")
        if path.exists():
            continue
        if mode == "en":
            sentences = [r["Report_en"].strip() for r in rows]
        elif mode == "es":
            sentences = [r["Report"].strip() for r in rows]
        else:
            raise ValueError("Invalid report field")
        assert all(sentences)
        emb = encode(enc, sentences)
        tmp = path.with_suffix(".pending")
        save_file(emb, str(tmp), metadata={"meta_sha256": search.META, "mode": mode})
        tmp.replace(path)
        print("done", mode, emb["text"].shape, flush=True)
