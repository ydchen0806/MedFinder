"""MedFinder dual-view retrieval on frozen CT and report features."""

import torch
from boost import Encoder
from torch import nn
from torch.nn import functional as F


def unit(x):
    return F.normalize(x.float(), dim=-1)


class TokenProjection(nn.Module):
    def __init__(self, width, output, dropout):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.project = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(width, output, bias=False)
        )

    @torch.no_grad()
    def initialize(self, x):
        # Training-set statistics only. Avoid materializing a second copy of all CT regions.
        x = x.flatten(0, -2).float()
        var, mean = torch.var_mean(x, 0)
        self.center.copy_(mean)
        self.scale.copy_(var.clamp_min(1e-9).pow(0.25))

    def forward(self, x):
        x = unit((x.float() - self.center) / self.scale)
        return self.project(x * 8)


class CrossView(nn.Module):
    """Each query token attends only to tokens of the same scan's other view."""

    def __init__(self, drop):
        super().__init__()
        self.regions = TokenProjection(1080, 256, drop * 0.65)
        self.output = nn.Sequential(
            nn.GELU(), nn.Dropout(drop), nn.Linear(256, 512, bias=False)
        )
        nn.init.zeros_(self.output[-1].weight)

    @staticmethod
    def attend(a, b):
        similarity = unit(a) @ unit(b).transpose(1, 2)
        context = (similarity * 10).softmax(-1) @ b
        # Channel-wise agreement gates the source before spatial pooling (Eqs. 5-6).
        weights = (unit(a) * unit(context) * (a.size(-1) ** 0.5)).softmax(-1)
        return a * (weights * a.size(-1)) + context

    def forward(self, a, b, attention):
        x, y = self.regions(a), self.regions(b)
        if attention:
            x, y = self.attend(x, y) * 0.5, self.attend(y, x) * 0.5
        return self.output(x).mean(1), self.output(y).mean(1)


class DualView(nn.Module):
    """Shared image tower, within-scan attention and continuous English report windows."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.image = Encoder(2672, cfg["drop"])
        self.text = Encoder(1536, cfg["drop"])
        self.local = CrossView(cfg["drop"])
        if cfg["windows"]:
            self.biomed = TokenProjection(
                2048 if cfg.get("clinical") else 512, 384, cfg["drop"]
            )
            self.readout = nn.Sequential(
                nn.GELU(), nn.Dropout(cfg["drop"]), nn.Linear(384, 512, bias=False)
            )
            nn.init.zeros_(self.readout[-1].weight)

    @torch.no_grad()
    def initialize(self, train, eligible=None):
        a, b, left, right, en, es, bio = train
        self.image.initialize(torch.cat((a, b)), self.cfg["power"])
        self.text.initialize(torch.cat((en[:eligible], es)), self.cfg["power"])
        self.local.regions.initialize(torch.cat((left, right)))
        if self.cfg["windows"]:
            self.biomed.initialize(bio[:eligible, :3])

    def encode_image(self, a, b, left, right):
        x = self.image(a)
        y = self.image(b)
        add_x, add_y = self.local(left, right, self.cfg["attend"])
        x, y = unit(x + add_x), unit(y + add_y)
        # Eq. 4, squared distance summed over embedding dimensions.
        mse = 0.5 * (x - y).square().sum(1).mean()
        return unit(x + y), mse

    def encode_text(self, report, bio=None):
        y = self.text(report)
        if bio is None or not self.cfg["windows"]:
            return y
        if self.training:
            idx = torch.randint(4, (len(bio),), device=bio.device)
            windows = bio[torch.arange(len(bio), device=bio.device), idx, None]
        else:
            windows = bio[:, :3]
        extra = self.readout(self.biomed(windows)).mean(1)
        return unit(y + extra)

    def forward(self, batch, labels):
        a, b, left, right, en, es, bio = batch
        z, mse = self.encode_image(a, b, left, right)
        anchor = unit(a[:, :512] + b[:, :512])
        loss = self.cfg["consistency"] * mse
        for j, (text, windows) in enumerate(((en, bio), (es, None))):
            idx = labels[:, j]
            image, prior_image = z, anchor
            if j == 0 and self.cfg.get("extra_spanish"):
                use = idx >= 0
                idx, text, windows = idx[use], text[use], windows[use]
                image, prior_image = z[use], anchor[use]
                if len(idx) < 2:
                    continue
            y = self.encode_text(text, windows)
            sim = image @ y.T * self.cfg["temperature"]
            pos = (idx[:, None] == idx[None]).float()
            target = pos / pos.sum(1, keepdim=True)
            ce = (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target)) / 2
            prior = (
                1
                - ((image * prior_image).sum(1) + (y * text[:, :512]).sum(1)).mean() / 2
            )
            loss = loss + (ce + self.cfg["prior"] * prior) / 2
        return loss


@torch.inference_mode()
def encode(net, data, batch=256):
    net.eval()
    a, b, left, right, en, _, bio = data
    images, reports = [], []
    for i in range(0, len(en), batch):
        r = slice(i, i + batch)
        images.append(net.encode_image(a[r], b[r], left[r], right[r])[0])
        reports.append(net.encode_text(en[r], bio[r]))
    return torch.cat(images), torch.cat(reports)
