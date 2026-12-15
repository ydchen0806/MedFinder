"""MedFinder reimplementation for zipped BIMCV-R. See README for protocol differences."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from metrics import metrics, selection, split_patients
from prepare import records, SHAPE


def make_splits(rows, split):
    if split == 'patient':
        return split_patients([r['PatientID'] for r in rows])
    n = len(rows)
    return np.split(np.arange(n), [int(.7*n), int(.8*n)])


class Pairs(Dataset):
    def __init__(self, folder, text, indices):
        self.folder, self.text, self.indices = folder, text, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = self.indices[j]
        with np.load(self.folder / f'{i:04d}.npz', allow_pickle=False) as f:
            v = torch.from_numpy(f['ct'])
        if v.shape != SHAPE:
            raise ValueError(f'Unexpected shape at row {i}')
        return v, self.text[i]


class MedFinder(nn.Module):
    def __init__(self, arch='base'):
        super().__init__()
        width, layers, heads = {'base': (768, 12, 12), 'small': (384, 6, 6),
                                'tiny': (192, 3, 3)}[arch]
        self.patch = nn.Conv3d(1, width, kernel_size=16, stride=16)
        self.pos = nn.Parameter(torch.randn(1, int(np.prod(np.array(SHAPE)//16)), width) * .02)
        block = nn.TransformerEncoderLayer(width, heads, width*4, batch_first=True,
                                           activation='gelu', dropout=.1, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)
        for layer in self.encoder.layers:
            for p in layer.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        self.image_proj = nn.Linear(width, 512)
        self.text_proj = nn.Linear(512, 512)
        self.logit_scale = nn.Parameter(torch.tensor(2.65926))

    def tokens(self, ct):
        ct = (ct.float().clamp(-1000, 500) + 250) / 750
        x = self.patch(ct[:, None]).flatten(2).transpose(1, 2)
        return self.encoder(x + self.pos)

    def encode_image(self, ct):
        return F.normalize(self.image_proj(self.tokens(ct).mean(1)).float())

    def encode_text(self, text):
        return F.normalize(self.text_proj(text.float()).float())

    def forward(self, ct, text):
        # Augment inside each scan. No features or attention across patients.
        def view(v):
            shifts = torch.randint(-3, 4, (2,)).tolist()
            x = torch.roll(v, shifts, (-1, -2))
            return x + torch.randn_like(x) * 20
        a = self.tokens(view(ct.float()))
        b = self.tokens(view(ct.float()))
        def fuse(u, v):
            q, k = F.normalize(u, dim=-1), F.normalize(v, dim=-1)
            return u + F.scaled_dot_product_attention(q[:, None], k[:, None],
                                                      v[:, None], scale=10.)[:, 0]
        z = (fuse(a, b) + fuse(b, a)).mean(1) * .5
        image = F.normalize(self.image_proj(z).float())
        j = torch.randint(text.size(1), (len(text),), device=text.device)
        t = self.encode_text(text[torch.arange(len(text), device=text.device), j])
        scores = image @ t.T * self.logit_scale.exp().clamp(max=100)
        targets = torch.arange(len(ct), device=ct.device)
        match = .5 * (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets))
        mse = F.mse_loss(a.mean(1).float(), b.mean(1).float())
        return match + mse


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    images, texts = [], []
    for v, t in loader:
        images.append(model.encode_image(v.to(device)).cpu())
        texts.append(model.encode_text(t[:, :3].to(device)).mean(1).cpu())
    return metrics(torch.cat(images), torch.cat(texts))


def main():
    p = argparse.ArgumentParser()
    for arg in ('meta', 'cache', 'text', 'output'):
        p.add_argument(arg, type=Path)
    p.add_argument('--arch', choices=['base', 'small', 'tiny'], default='base')
    p.add_argument('--split', choices=['patient', 'row'], default='patient')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    random.seed(1194)
    np.random.seed(1194)
    torch.manual_seed(1194)
    dev = torch.device(a.device)
    rows = records(a.meta)
    digest = hashlib.sha256(a.meta.read_bytes()).hexdigest()
    with safe_open(a.text, framework='pt') as f:
        if f.metadata()['meta_sha256'] != digest:
            raise ValueError('Mismatched text metadata')
        features = f.get_tensor('text')
    assert features.shape == (len(rows), 4, 512)
    splits = make_splits(rows, a.split)
    missing = sum(not (a.cache / f'{i:04d}.npz').exists() for i in range(len(rows)))
    if missing:
        raise ValueError(f'Incomplete CT cache, {missing} rows missing')
    if a.batch < 2 or a.batch > len(splits[0]) or a.epochs < 1:
        raise ValueError('Invalid training configuration')
    def loader(i):
        return DataLoader(Pairs(a.cache, features, splits[i]), batch_size=a.batch,
                          shuffle=i == 0, drop_last=i == 0, num_workers=a.workers,
                          persistent_workers=a.workers > 0, pin_memory=dev.type == 'cuda')
    model = MedFinder(a.arch).to(dev)
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / 'model.safetensors'
    spec = {'split': a.split, 'sizes': list(map(len, splits)), 'arch': a.arch, 'seed': 1194,
            'meta_sha256': digest, 'batch': a.batch, 'lr': a.lr, 'epochs': a.epochs,
            'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if not a.eval_only:
        if path.exists():
            raise FileExistsError('Use a fresh output directory for each training run')
        train, val = loader(0), loader(1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.05)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs)
        amp = dev.type == 'cuda' and torch.cuda.is_bf16_supported()
        best = -1
        for epoch in range(a.epochs):
            model.train()
            total = 0.
            for v, t in train:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(dev.type, enabled=amp, dtype=torch.bfloat16):
                    loss = model(v.to(dev), t.to(dev))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += loss.item()
            schedule.step()
            result = evaluate(model, val, dev)
            print(json.dumps(dict(epoch=epoch+1, loss=total/len(train), val=result)), flush=True)
            if selection(result) > best:
                best = selection(result)
                save_file(model.state_dict(), str(path))
                info = dict(spec, best_epoch=epoch+1, validation=result)
                (a.output / 'config.json').write_text(json.dumps(info, indent=2))
    cfg = json.loads((a.output / 'config.json').read_text())
    if any(cfg[k] != spec[k] for k in ('arch', 'split', 'meta_sha256')):
        raise ValueError('Use the original training architecture, split and metadata')
    model.load_state_dict(load_file(str(path)), strict=True)
    test = evaluate(model, loader(2), dev)
    print(json.dumps(test, indent=2))
    if not a.eval_only:
        (a.output / 'evaluation.json').write_text(json.dumps(test, indent=2))


if __name__ == '__main__':
    main()
