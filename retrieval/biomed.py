"""Freeze the public BiomedCLIP text tower and cache 100-word windows."""
import argparse
import hashlib
import random
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import save_file

from prepare import records

REVISION = '9f341de24bfb00180f1b847274256e9b65a3a32e'
DIGEST = '52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be'


def inputs(root):
    if root is None:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download('microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
                                      revision=REVISION, allow_patterns=['*.json', '*.bin', 'vocab.txt']))
    path = root / 'open_clip_pytorch_model.bin'
    with path.open('rb') as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            sha.update(block)
    if sha.hexdigest() != DIGEST:
        raise ValueError('Unexpected BiomedCLIP checkpoint SHA-256')
    return root, path


class FrozenText(nn.Module):
    def __init__(self, root=None):
        super().__init__()
        from tokenizers import Tokenizer
        from transformers import BertConfig, BertModel
        root, path = inputs(root)
        self.tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token='[PAD]')
        state = torch.load(path, weights_only=True, map_location='cpu')
        weights = {k.removeprefix('text.'): v for k, v in state.items() if k.startswith('text.')}
        weights.pop('transformer.embeddings.position_ids', None)
        vocab = weights['transformer.embeddings.word_embeddings.weight'].shape[0]
        cfg = BertConfig(vocab_size=vocab, hidden_size=768, num_hidden_layers=12,
                         num_attention_heads=12, intermediate_size=3072, layer_norm_eps=1e-12)
        self.transformer = BertModel(cfg, add_pooling_layer=False)
        h = weights['proj.0.weight'].shape[0]
        self.proj = nn.Sequential(nn.Linear(768, h, bias=False), nn.GELU(), nn.Linear(h, 512, bias=False))
        self.load_state_dict(weights, strict=True)
        self.eval().requires_grad_(False)

    def forward(self, strings):
        device = next(self.parameters()).device
        tok = self.tokenizer.encode_batch(strings)
        ids = torch.tensor([s.ids for s in tok], device=device)
        mask = torch.tensor([s.attention_mask for s in tok], device=device)
        out = self.transformer(input_ids=ids, attention_mask=mask)
        return self.proj(out.last_hidden_state[:, 0])


def windows(text, rng):
    words = text.split()
    last = max(0, len(words) - 100)
    return [' '.join(words[i:i+100]) for i in (0, last//2, last, rng.randint(0, last))]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('meta', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    rng = random.Random(1194)
    texts = [s for r in records(args.meta) for s in windows(r['Report_en'], rng)]
    unique = sorted(set(texts), key=lambda t: (len(t), t))
    model = FrozenText(args.weights).to(args.device)
    chunks = []
    for i in range(0, len(unique), 64):
        chunks.append(model(unique[i:i+64]).float().cpu())
    vectors = dict(zip(unique, torch.cat(chunks)))
    features = torch.stack([vectors[s] for s in texts]).view(-1, 4, 512)
    if not torch.isfinite(features).all():
        raise ValueError('Nonfinite text features')
    save_file({'text': features}, str(args.output), metadata={
        'revision': REVISION, 'meta_sha256': hashlib.sha256(args.meta.read_bytes()).hexdigest()})
    print('Cached', features.shape, flush=True)


if __name__ == '__main__':
    main()
