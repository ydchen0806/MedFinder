"""A small feature-level retrieval experiment. No CT or report data in the checkpoint."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from metrics import metrics, selection, split_patients
from prepare import records

SHA = '3d795370fe2b17a5a31c97f7750475439a6e286b401c130d2c79d084dcbf624c'


class RetrievalAdapter(nn.Module):
    """Residual maps on SPECTRE-Large image and report projections."""
    def __init__(self):
        super().__init__()
        for name in ('image', 'text'):
            self.register_buffer(name + '_mean', torch.zeros(512))
            setattr(self, name, nn.Linear(512, 512, bias=False))
            nn.init.zeros_(getattr(self, name).weight)

    def encode_image(self, x):
        x = F.normalize(F.normalize(x.float()) - self.image_mean)
        return F.normalize(x + self.image(x))

    def encode_text(self, y):
        y = F.normalize(F.normalize(y.float()) - self.text_mean)
        return F.normalize(y + self.text(y))

    def forward(self, x, y):
        return self.encode_image(x) @ self.encode_text(y).T

    @classmethod
    def load(cls, path):
        model = cls()
        model.load_state_dict(load_file(str(path)))
        return model.eval()


def inputs(path, meta):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError('Expected the corrected v5 BIMCV-R features')
    with np.load(path, allow_pickle=False) as d:
        names = [Path(s).name for s in d['volume_names']]
        x = torch.from_numpy(d['proj_embeds'])
        y = torch.from_numpy(d['text_embeds'])
    lookup = {Path(r['path']).name: r for r in records(meta)}
    assert len(set(names)) == 317 and x.shape == y.shape == (317, 512)
    assert len({lookup[k]['Report_en'] for k in names}) == len(names)
    ids = [lookup[k]['PatientID'] for k in names]
    return x, y, split_patients(ids)


@torch.no_grad()
def evaluate(model, x, y, idx):
    return metrics(model.encode_image(x[idx]), model.encode_text(y[idx]))


def train(x, y, tr, va):
    torch.manual_seed(1194)
    logs = []
    best_score = -1
    for lr in (0.0003, 0.001, 0.003):
        model = RetrievalAdapter().to(x.device)
        model.image_mean.copy_(F.normalize(x[tr]).mean(0))
        model.text_mean.copy_(F.normalize(y[tr]).mean(0))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.1)
        labels = torch.arange(len(tr), device=x.device)
        for step in range(1, 101):
            opt.zero_grad(set_to_none=True)
            a = F.dropout(F.normalize(x[tr]), p=.15)
            b = F.dropout(F.normalize(y[tr]), p=.15)
            logits = model(a, b) / .05
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            loss.backward()
            opt.step()
            if step in (1, 5, 10, 20, 40, 70, 100):
                result = evaluate(model, x, y, va)
                score = selection(result)
                logs.append(dict(lr=lr, step=step, loss=loss.item(), val_MRR=score))
                if score > best_score:
                    best_score, best, chosen = score, deepcopy(model), logs[-1]
    return best.eval().cpu(), chosen, logs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('features', type=Path)
    p.add_argument('meta', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--evaluate', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    torch.set_num_threads(2)
    x, y, (tr, va, te) = inputs(a.features, a.meta)
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / 'model.safetensors'
    if not a.evaluate:
        model, chosen, trials = train(x.to(a.device), y.to(a.device), tr, va)
        save_file(model.state_dict(), str(path))
        log = dict(chosen=chosen, trials=trials, device=a.device, torch=torch.__version__,
                   source_sha256=SHA, meta_sha256=hashlib.sha256(a.meta.read_bytes()).hexdigest(),
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (a.output / 'training.json').write_text(json.dumps(log, indent=2))
        print(chosen)
    model = RetrievalAdapter.load(path)
    result = dict(split=[len(tr), len(va), len(te)], seed=1194, checkpoint=hashlib.sha256(
        path.read_bytes()).hexdigest(), raw=metrics(x[te], y[te]),
        adapter=evaluate(model, x, y, te))
    if not a.evaluate:
        (a.output / 'evaluation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
