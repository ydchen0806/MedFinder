"""Paired retrieval comparison on the first 25 complete BIMCV-R archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import random
import time
import zipfile

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from pilot_checks import matches_release
import medfinder as mf
import train_search as search
from metrics import selection
from prepare import SHAPE, store

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'pilot25_archives.json'
ARCHIVE_HASH = '9c905205c03a76bc58961a6a5229c10ef3afabd10340101303c92a0c8d0a6774'
MODES = ('single', 'dual')
SEED, BATCH, EPOCHS = 1194, 32, 8


def split(args):
    meta = args.data / 'meta_1.zip'
    assert search.digest(meta) == search.META and search.digest(MANIFEST) == ARCHIVE_HASH
    rows = mf.records(meta)
    table = {Path(r['path']).name: i for i, r in enumerate(rows)}
    manifest = json.loads(MANIFEST.read_text())
    assert len(manifest) == 25
    selected = set()
    args.cache.mkdir(parents=True, exist_ok=True)
    for name, sha in manifest.items():
        archive = args.data / name
        if args.receipts:
            # Optional for an existing private ingestion job with SHA-256 receipts.
            assert (args.receipts / (name + '.verified')).read_text().strip() == sha
        elif search.digest(archive) != sha:
            raise ValueError('Archive checksum mismatch')
        with zipfile.ZipFile(archive) as z:
            items = [v for v in z.infolist() if v.filename.endswith('.nii.gz')]
            if args.receipts:
                assert int((args.receipts / (name + '.prepared')).read_text()) == len(items)
            for member in items:
                i = table[Path(member.filename).name]
                assert i not in selected
                selected.add(i)
                if not (args.cache / f'{i:04d}.npz').is_file():
                    if args.receipts:
                        raise FileNotFoundError('Incomplete prepared archive')
                    store(z.read(member), args.cache, i)
    groups = [[int(i) for i in group if i in selected]
              for group in mf.make_splits(rows, 'patient')]
    assert len(selected) == 4371 and list(map(len, groups)) == [3044, 452, 875]
    patients = [{rows[i]['PatientID'] for i in g} for g in groups]
    assert list(map(len, patients)) == [2325, 351, 688]
    assert len(set.union(*patients)) == sum(map(len, patients))
    groups[0] = search.filtered_train(rows, groups[0], args.data / 'BIMCV-R.csv').tolist()
    assert len(groups[0]) == 2839
    with safe_open(args.text, framework='pt') as fp:
        assert fp.metadata()['meta_sha256'] == search.META
        assert fp.metadata()['revision'] == search.biomed.REVISION
        texts = fp.get_tensor('text')
    assert texts.shape == (8069, 4, 512) and torch.isfinite(texts).all()
    print('Eligible pairs', list(map(len, groups)), 'distinct patients',
          [len({rows[i]['PatientID'] for i in g}) for g in groups], flush=True)
    return groups, texts


def materialize(args, ids, text):
    print('Loading', len(ids), 'CTs', flush=True)
    x = torch.empty((len(ids), *SHAPE), dtype=torch.int16)
    def read(i):
        with np.load(args.cache / f'{ids[i]:04d}.npz', allow_pickle=False) as data:
            v = data['ct']
        if v.shape != SHAPE or v.dtype != np.int16 or not -1024 <= v.min() < v.max() <= 2048:
            raise ValueError('Invalid CT cache entry')
        x[i].copy_(torch.from_numpy(v))
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(read, range(len(ids))))
    if args.resident:
        x = x.to(args.device)
    return x, text[ids].to(args.device)


def batches(data, device):
    x, t = data
    for i in range(0, len(x), BATCH):
        yield x[i:i+BATCH].to(device), t[i:i+BATCH]


def single(model, x, text):
    shifts = torch.randint(-3, 4, (2,)).tolist()
    view = torch.roll(x.float(), shifts, (-1, -2))
    image = model.encode_image(view + torch.randn_like(view) * 20)
    j = torch.randint(text.size(1), (len(text),), device=text.device)
    y = torch.arange(len(x), device=text.device)
    t = model.encode_text(text[y, j])
    scores = image @ t.T * model.logit_scale.exp().clamp(max=100)
    return (F.cross_entropy(scores, y) + F.cross_entropy(scores.T, y)) * .5


def spec():
    return dict(arch='base', split='patient-25', sizes=[2839, 452, 875], seed=SEED,
                batch=BATCH, epochs=EPOCHS, initialization='biomed-filtered', lr=1e-5,
                projection_lr=1e-4, meta_sha256=search.META, archives_sha256=ARCHIVE_HASH,
                source_sha256=search.digest(mf.__file__), search_sha256=search.digest(search.__file__),
                pilot_sha256=search.digest(__file__))


def fit(args, groups, texts):
    mode = args.mode
    folder = args.output / mode
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / 'completed.json').exists()
    seed = SEED
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = args.device
    order = torch.Generator().manual_seed(seed)
    model = mf.MedFinder('base')
    search.initialize(model, args.weights)
    model.to(device)
    val = materialize(args, groups[1], texts)
    baseline = mf.evaluate(model, batches(val, device), device)
    print('Untrained validation', json.dumps(baseline), flush=True)
    search.write(folder / 'initial.json', baseline)
    train, text = materialize(args, groups[0], texts)
    trunk, heads = [], []
    for name, param in model.named_parameters():
        (heads if name.startswith(('image_proj.', 'text_proj.', 'logit_scale')) else trunk).append(param)
    optimizer = torch.optim.AdamW([dict(params=trunk, lr=1e-5), dict(params=heads, lr=1e-4)],
                                  weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    best = -1.
    use_amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    steps = len(train) // BATCH
    with (folder / 'history.jsonl').open('w') as log:
        for epoch in range(1, EPOCHS + 1):
            start = time.monotonic()
            model.train()
            total = 0.
            permutation = torch.randperm(len(train), generator=order)[:steps*BATCH]
            for step, pick in enumerate(permutation.reshape(-1, BATCH), 1):
                i = pick.to(train.device)
                x = train.index_select(0, i).to(device)
                t = text.index_select(0, pick.to(device))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                    loss = model(x, t) if mode == 'dual' else single(model, x, t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                total += loss.item()
                if step in (1, steps // 2):
                    print(mode, epoch, step, 'loss', round(total/step, 5),
                          'seconds', round(time.monotonic()-start, 2), flush=True)
            schedule.step()
            metrics = mf.evaluate(model, batches(val, device), device)
            row = dict(epoch=epoch, loss=total/steps, validation=metrics)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(mode, 'epoch', epoch, 'loss', round(total/steps, 5),
                  'MRR', round(selection(metrics), 6), 's', round(time.monotonic()-start, 1), flush=True)
            if selection(metrics) > best:
                best = selection(metrics)
                tmp = folder / 'temp.safetensors'
                save_file(model.state_dict(), str(tmp))
                tmp.replace(folder / 'model.safetensors')
                chosen = dict(spec(), variant=mode, best_epoch=epoch, validation=metrics)
                search.write(folder / 'best.json', chosen)
    chosen['sha256'] = search.digest(folder / 'model.safetensors')
    search.write(folder / 'completed.json', chosen)


def evaluate(args, groups, texts):
    root = args.output
    if args.mode == 'select':
        results = [json.loads((root / m / 'completed.json').read_text()) for m in MODES]
        assert [cfg['variant'] for cfg in results] == list(MODES)
        assert all(matches_release(cfg, spec()) for cfg in results)
        assert json.loads((root / 'single/initial.json').read_text()) == json.loads(
            (root / 'dual/initial.json').read_text())
        cfg = max(results, key=lambda z: selection(z['validation']))
        search.write(root / 'search.json', results)
        search.write(root / 'config.json', cfg)
        import shutil
        shutil.copyfile(root / cfg['variant'] / 'model.safetensors', root / 'model.safetensors')
    else:
        cfg = json.loads((root / 'config.json').read_text())
        results = json.loads((root / 'search.json').read_text())
        assert cfg == max(results, key=lambda z: selection(z['validation']))
    assert matches_release(cfg, spec())
    path = root / 'model.safetensors'
    assert search.digest(path) == cfg['sha256']
    state = load_file(str(path))
    assert all(torch.isfinite(t).all() for t in state.values())
    model = mf.MedFinder('base')
    model.load_state_dict(state, strict=True)
    model.to(args.device)
    val = materialize(args, groups[1], texts)
    scores = mf.evaluate(model, batches(val, args.device), args.device)
    if scores != cfg['validation']:
        print('Validation differs after reload', flush=True)
        if args.mode == 'select':
            raise ValueError('Validation mismatch on selection')
    test = materialize(args, groups[2], texts)
    metrics = mf.evaluate(model, batches(test, args.device), args.device)
    if args.mode == 'select':
        search.write(root / 'evaluation.json', metrics)
    else:
        reference = json.loads((root / 'evaluation.json').read_text())
        print('Matches reference', reference == metrics and scores == cfg['validation'])
    print(cfg['variant'], 'epoch', cfg['best_epoch'], json.dumps(metrics), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=MODES + ('select', 'check'))
    for item in ['data', 'cache', 'text', 'output']:
        parser.add_argument(item, type=Path)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--receipts', type=Path)
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--resident', action='store_true', help='Keep images in GPU memory during training')
    args = parser.parse_args()
    groups, texts = split(args)
    if args.mode in MODES:
        fit(args, groups, texts)
    else:
        evaluate(args, groups, texts)
