"""Validation-only search for MedFinder. Run alongside the GitHub reproduction files."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

import biomed
import medfinder as mf
from metrics import selection

EPOCHS, BATCH, SEED = 30, 32, 1194
CANDIDATES = [('scratch', 1e-4, 1e-4), ('biomed', 1e-5, 1e-4),
              ('biomed-filtered', 1e-5, 1e-4)]
META = 'aa01c4a00e3979f89f74b862ce2411c84a8e7c3e459c02a153bc6f22c13947ce'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


@torch.no_grad()
def initialize(model, root):
    """Inflate BiomedCLIP patches to 16 slices and resize spatial positions."""
    _, path = biomed.inputs(root)
    state = torch.load(path, map_location='cpu', weights_only=True)
    v = {k[13:]: x for k, x in state.items() if k.startswith('visual.trunk.')}
    weight = v['patch_embed.proj.weight'].sum(1, keepdim=True)
    model.patch.weight.copy_(weight.unsqueeze(2).expand(-1, -1, 16, -1, -1) / 16)
    model.patch.bias.copy_(v['patch_embed.proj.bias'])
    pos = v['pos_embed'][:, 1:].transpose(1, 2).reshape(1, 768, 14, 14)
    pos = F.interpolate(pos, (10, 10), mode='bicubic', align_corners=False)
    model.pos.copy_(pos.flatten(2).transpose(1, 2).repeat(1, 6, 1) + model.pos * .1)
    keymap = {'norm1': 'norm1', 'norm2': 'norm2', 'self_attn.out_proj': 'attn.proj',
              'linear1': 'mlp.fc1', 'linear2': 'mlp.fc2'}
    for i, layer in enumerate(model.encoder.layers):
        src = f'blocks.{i}.'
        own = {}
        for suffix in ['weight', 'bias']:
            for new, old in keymap.items():
                own[new + '.' + suffix] = v[src + old + '.' + suffix]
            own['self_attn.in_proj_' + suffix] = v[src + 'attn.qkv.' + suffix]
        layer.load_state_dict(own, strict=True)
    model.encoder.norm.load_state_dict({k: v['norm.' + k] for k in ('weight', 'bias')})
    model.image_proj.weight.copy_(state['visual.head.proj.weight'])
    model.image_proj.bias.zero_()
    nn.init.eye_(model.text_proj.weight)
    model.text_proj.bias.zero_()


def fit(folder, dataset, device, weights, spec, trial, workers=4, smoke=False):
    mode, backbone, head = trial
    spec = dict(spec, eligible_training_pairs=len(dataset[0]))
    folder.mkdir(parents=True, exist_ok=True)
    finished = folder / 'completed.json'
    if finished.exists():
        cfg = json.loads(finished.read_text())
        assert all(cfg[k] == v for k, v in spec.items()) and cfg['initialization'] == mode
        assert digest(folder / 'model.safetensors') == cfg['sha256']
        return cfg
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = mf.MedFinder('base')
    if mode.startswith('biomed'):
        initialize(model, weights)
    model.to(device)
    trunk, tops = [], []
    for name, param in model.named_parameters():
        (tops if name.startswith(('image_proj.', 'text_proj.', 'logit_scale')) else trunk).append(param)
    optim = torch.optim.AdamW([dict(params=trunk, lr=backbone), dict(params=tops, lr=head)],
                              weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, spec['epochs'])
    def loader(index):
        return DataLoader(dataset[index], batch_size=spec['batch'], shuffle=index == 0,
                          drop_last=index == 0, num_workers=workers, pin_memory=device.type == 'cuda',
                          persistent_workers=workers > 0)
    train, valid = loader(0), loader(1)
    assert len(train) > 0
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    best, chosen = -1, None
    with (folder / 'history.jsonl').open('w') as log:
        for epoch in range(1, spec['epochs'] + 1):
            total = 0.
            model.train()
            for v, t in train:
                optim.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp, dtype=torch.bfloat16):
                    loss = model(v.to(device), t.to(device))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optim.step()
                total += loss.item()
            schedule.step()
            val = mf.evaluate(model, valid, device)
            row = dict(epoch=epoch, loss=total / len(train), validation=val)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(spec['split'], mode, epoch, round(row['loss'], 6), round(selection(val), 6), flush=True)
            if selection(val) > best:
                best = selection(val)
                temp = folder / 'temp.safetensors'
                save_file(model.state_dict(), str(temp))
                temp.replace(folder / 'model.safetensors')
                chosen = dict(spec, best_epoch=epoch, initialization=mode, lr=backbone,
                              projection_lr=head, validation=val)
    chosen['sha256'] = digest(folder / 'model.safetensors')
    if not smoke:
        write(finished, chosen)
    return chosen


def filtered_train(rows, train, csv_path):
    """Restrict only the third training run to pairs in the top-level release."""
    if digest(csv_path) != '552752228710102c9751dc73dfcd1b143954f754bf2b798b0f7f7849e62e11eb':
        raise ValueError('Use the official BIMCV-R.csv from the pinned dataset revision')
    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        available = {Path(x['path']).name: x for x in csv.DictReader(f)}
    if len(available) != 7518:
        raise ValueError('Unexpected number of eligible scans')
    keep = []
    for i in train:
        row = rows[i]
        match = available.get(Path(row['path']).name)
        if match is None:
            continue
        if any(match[k] != row[k] for k in ('PatientID', 'ReportID', 'Report_en')):
            raise ValueError('Mismatched training pair')
        keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def run(args):
    out = args.output
    assert digest(args.meta) == META
    rows = mf.records(args.meta)
    with safe_open(args.text, framework='pt') as f:
        assert f.metadata()['meta_sha256'] == META and f.metadata()['revision'] == biomed.REVISION
        texts = f.get_tensor('text')
    assert texts.shape == (8069, 4, 512) and torch.isfinite(texts).all()
    splits = mf.make_splits(rows, args.split)
    sizes = list(map(len, splits))
    assert sizes == {'patient': [5669, 787, 1613], 'row': [5648, 807, 1614]}[args.split]
    assert all((args.cache / f'{i:04d}.npz').is_file() for i in range(len(rows)))
    spec = dict(arch='base', split=args.split, sizes=sizes, seed=SEED, batch=BATCH, epochs=EPOCHS,
                meta_sha256=META, source_sha256=digest(mf.__file__), search_sha256=digest(__file__))
    device = torch.device(args.device)
    data = [mf.Pairs(args.cache, texts, x) for x in splits]
    clean = filtered_train(rows, splits[0], args.meta.with_name('BIMCV-R.csv'))
    assert len(clean) == {'patient': 5288, 'row': 5104}[args.split]
    configs = []
    for trial in CANDIDATES:
        train = mf.Pairs(args.cache, texts, clean) if trial[0] == 'biomed-filtered' else data[0]
        configs.append(fit(out / trial[0], [train, data[1]], device, args.weights,
                           spec, trial, args.workers))
    cfg = max(configs, key=lambda c: selection(c['validation']))
    chosen = out / cfg['initialization']
    model = mf.MedFinder('base')
    state = load_file(str(chosen / 'model.safetensors'))
    model.load_state_dict(state, strict=True)
    assert all(torch.isfinite(x).all() for x in state.values())
    model.to(device)
    write(out / 'search.json', configs)
    write(out / 'config.json', cfg)
    temp = out / 'temp.safetensors'
    shutil.copyfile(chosen / 'model.safetensors', temp)
    assert digest(temp) == cfg['sha256']
    temp.replace(out / 'model.safetensors')
    test = DataLoader(data[2], batch_size=BATCH, num_workers=args.workers, shuffle=False)
    result = mf.evaluate(model, test, device)
    write(out / 'evaluation.json', result)
    print(args.split, 'selected', cfg['initialization'], cfg['best_epoch'], json.dumps(result))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('meta', 'cache', 'text', 'output'):
        ap.add_argument(name, type=Path)
    ap.add_argument('--weights', type=Path)
    ap.add_argument('--split', choices=['patient', 'row'], required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--workers', type=int, default=4)
    run(ap.parse_args())
