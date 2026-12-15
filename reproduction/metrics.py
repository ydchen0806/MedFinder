"""Exact, complete gallery retrieval with a deterministic tie break."""
import hashlib
import numpy as np
import torch


def split_patients(ids, seed=1194):
    def key(x):
        return hashlib.sha256(f'{seed}/{x}'.encode()).digest()
    unique = sorted(set(ids), key=key)
    a, b = int(.7 * len(unique)), int(.8 * len(unique))
    groups = (unique[:a], unique[a:b], unique[b:])
    return tuple(np.flatnonzero(np.isin(ids, g)) for g in groups)


def ranking(scores):
    s = scores.detach().float().cpu().numpy()
    if s.ndim != 2 or s.shape[0] != s.shape[1] or not len(s) or not np.isfinite(s).all():
        raise ValueError('Expected a finite, square score matrix')
    order = np.argsort(-s, axis=1, kind='stable')
    rank = (order == np.arange(len(s))[:, None]).argmax(1) + 1
    out = {f'R@{k}': float((rank <= k).mean() * 100) for k in [1, 5, 10]}
    return dict(out, MdR=float(np.median(rank)), MnR=float(rank.mean()),
                MRR=float((1 / rank).mean()))


def metrics(x, y):
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError('Provide one aligned row per CT and report')
    s = torch.nn.functional.normalize(x.float()) @ torch.nn.functional.normalize(y.float()).T
    return {'i2t': ranking(s), 't2i': ranking(s.T)}


def selection(result):
    return sum(d['MRR'] for d in result.values()) / 2
