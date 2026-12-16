"""Four-archive MedFinder pilot with the full release's patient split."""
import argparse
from pathlib import Path
import json
import shutil
import zipfile

import torch
from torch.utils.data import DataLoader
from safetensors import safe_open
from safetensors.torch import load_file

from pilot_checks import matches_release
import medfinder as mf
import train_search as search
from prepare import store
from metrics import selection

ARCHIVES = {
    'CT_10_4.zip': '0451a976869b75a0e994149e81806481832c57ee6f0af2ad23bf3e92ccef7543',
    'CT_2_4.zip': '54aa87cf6f16059fa1d10c4e1b0083ef9b14be0ef969a0565d3a6a6e13eb07d6',
    'CT_5_4.zip': 'c599bc631c7a08cced4f6d5de5d8abfc2969a10ec4c3958d3dcf2073fd61b9c5',
    'CT_6_4.zip': 'dda0751872d848d90e276139eca194d46399aec4b2a69a0bd3ae1cbdedc8df7d',
}


def cohort(folder, cache, rows):
    by_name = {Path(r['path']).name: i for i, r in enumerate(rows)}
    selected = set()
    cache.mkdir(exist_ok=True, parents=True)
    for name, sha in ARCHIVES.items():
        path = folder / name
        if search.digest(path) != sha:
            raise ValueError(f'Invalid archive {name}')
        with zipfile.ZipFile(path) as zf:
            for item in zf.infolist():
                if not item.filename.endswith('.nii.gz'):
                    continue
                i = by_name[Path(item.filename).name]
                if i in selected:
                    raise ValueError('Duplicate CT')
                selected.add(i)
                if not (cache / f'{i:04d}.npz').exists():
                    store(zf.read(item), cache, i)
    assert len(selected) == 131
    groups = [[i for i in part if i in selected] for part in mf.make_splits(rows, 'patient')]
    assert list(map(len, groups)) == [91, 10, 30]
    patients = [{rows[i]['PatientID'] for i in g} for g in groups]
    assert len(set().union(*patients)) == 131
    return groups


def main(args):
    meta = args.data / 'meta_1.zip'
    assert search.digest(meta) == search.META
    rows = mf.records(meta)
    groups = cohort(args.data, args.cache, rows)
    with safe_open(args.text, framework='pt') as f:
        assert f.metadata()['meta_sha256'] == search.META
        assert f.metadata()['revision'] == search.biomed.REVISION
        text = f.get_tensor('text')
    assert text.shape == (8069, 4, 512) and torch.isfinite(text).all()
    device = torch.device(args.device)
    path = args.output
    data = [mf.Pairs(args.cache, text, g) for g in groups]
    spec = dict(arch='base', split='pilot131', sizes=[91, 10, 30], seed=1194, batch=32,
                epochs=30, meta_sha256=search.META, source_sha256=search.digest(mf.__file__),
                search_sha256=search.digest(search.__file__), pilot_sha256=search.digest(__file__))
    if not args.eval_only:
        clean = search.filtered_train(rows, groups[0], args.data / 'BIMCV-R.csv')
        assert len(clean) == 84
        results = []
        for trial in search.CANDIDATES:
            train = mf.Pairs(args.cache, text, clean) if trial[0] == 'biomed-filtered' else data[0]
            results.append(search.fit(path / trial[0], [train, data[1]], device,
                                      args.weights, spec, trial, args.workers))
        best = max(results, key=lambda x: selection(x['validation']))
        shutil.copyfile(path / best['initialization'] / 'model.safetensors', path / 'model.safetensors')
        search.write(path / 'config.json', best)
        search.write(path / 'search.json', results)
    cfg = json.loads((path / 'config.json').read_text())
    assert matches_release(cfg, spec)
    assert search.digest(path / 'model.safetensors') == cfg['sha256']
    state = load_file(str(path / 'model.safetensors'))
    model = mf.MedFinder('base')
    model.load_state_dict(state, strict=True)
    assert all(torch.isfinite(t).all() for t in state.values())
    loader = DataLoader(data[2], batch_size=32, num_workers=args.workers, shuffle=False)
    scores = mf.evaluate(model.to(device), loader, device)
    if args.eval_only:
        reference = json.loads((path / 'evaluation.json').read_text())
        print('Matches reference', scores == reference)
    else:
        search.write(path / 'evaluation.json', scores)
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data', 'cache', 'text', 'output'):
        p.add_argument(k, type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--weights', type=Path)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--eval-only', action='store_true')
    main(p.parse_args())
