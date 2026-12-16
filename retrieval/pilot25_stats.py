"""Patient bootstrap for paired retrieval with a fixed candidate gallery."""
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from pilot_checks import matches_release
import medfinder as mf
import train_search as search
from pilot25 import split, materialize, batches, spec, MODES
from metrics import selection, metrics


def score(path, cfg, data, device, expected):
    assert search.digest(path) == cfg['sha256']
    assert matches_release(cfg, spec())
    model = mf.MedFinder('base')
    model.load_state_dict(load_file(str(path)), strict=True)
    model.to(device)
    features = []
    def capture(x, y):
        features.extend((x, y))
        return metrics(x, y)
    with patch.object(mf, 'metrics', capture):
        actual = mf.evaluate(model, batches(data, device), device)
    x, y = features
    if actual != expected:
        print('Differences', {k:{m:v-expected[k][m] for m,v in q.items() if v!=expected[k][m]} for k,q in actual.items()},file=sys.stderr)
        raise ValueError('Rank changes on re-evaluation')
    with torch.inference_mode():
        matrix = (F.normalize(x.float()) @ F.normalize(y.float()).T).numpy()
    # Independently recover each target rank by counting better scores and
    # equally scoring candidates with an earlier gallery index.
    def ranks(s):
        target = np.diag(s)[:, None]
        earlier = np.arange(len(s))[None, :] < np.arange(len(s))[:, None]
        return 1 + ((s > target) | ((s == target) & earlier)).sum(1)
    r, t = ranks(matrix), ranks(matrix.T)
    for rank, key in [(r, 'i2t'), (t, 't2i')]:
        assert all(abs(np.mean(rank <= k)*100 - expected[key][f'R@{k}']) < 1e-8 for k in [1, 5, 10])
        assert abs((1/rank).mean() - expected[key]['MRR']) < 1e-10
    return np.stack([.5*(1/r + 1/t), 100.*(r <= 10), 100.*(t <= 10)], axis=1)


def interval(rows, ids, scores):
    patients = [rows[i]['PatientID'] for i in ids]
    unique, inv = np.unique(patients, return_inverse=True)
    n = len(unique)
    rng = np.random.default_rng(1194)
    sums = np.zeros((n, scores.shape[1]))
    np.add.at(sums, inv, scores)
    counts = np.bincount(inv)
    boot = []
    for _ in range(20):
        sample = rng.integers(0, n, size=(500, n))
        boot.append(sums[sample].sum(1) / counts[sample].sum(1)[:, None])
    lo, hi = np.quantile(np.concatenate(boot), [.025, .975], axis=0)
    return dict(queries=len(ids), patients=n, unique_reports=len({rows[i]['Report_en'] for i in ids}),
                mean=scores.mean(0).tolist(), lower=lo.tolist(), upper=hi.tolist())


def main(args):
    groups, texts = split(args)
    rows = mf.records(args.data / 'meta_1.zip')
    root = args.output
    configs = json.loads((root / 'search.json').read_text())
    chosen = json.loads((root / 'config.json').read_text())
    assert chosen == max(configs, key=lambda c: selection(c['validation']))
    result = {'columns': ['mean_MRR', 'i2t_R@10_pct', 't2i_R@10_pct'], 'draws': 10000,
              'method': 'query patient bootstrap, fixed gallery, percentile 95%'}
    if all((root / m / 'model.safetensors').is_file() for m in MODES):
        data = materialize(args, groups[1], texts)
        stats = {c['variant']: score(root / c['variant'] / 'model.safetensors', c, data,
                                     args.device, c['validation']) for c in configs}
        result['validation_dual_minus_single'] = interval(rows, groups[1], stats['dual'] - stats['single'])
    test = materialize(args, groups[2], texts)
    ref = json.loads((root / 'evaluation.json').read_text())
    scores = score(root / 'model.safetensors', chosen, test, args.device, ref)
    result['test'] = interval(rows, groups[2], scores)
    return result


if __name__ == '__main__':
    import contextlib
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'cache', 'text', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--receipts', type=Path)
    p.add_argument('--device', type=torch.device, default=torch.device('cuda'))
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--resident', action='store_true')
    args = p.parse_args()
    # Keep stdout machine readable.
    with contextlib.redirect_stdout(sys.stderr):
        result = main(args)
    print(json.dumps(result, indent=2, allow_nan=False))
