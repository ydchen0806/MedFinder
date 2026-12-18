"""Unit tests for MedFinder view fusion and the validation protocol."""

import unittest

import torch

from dual import CrossView, DualView, encode, unit
from dual_extract import augment_ct, regions


def fake(n=12, device="cpu"):
    def emb(size):
        x = torch.randn(n, size, device=device)
        x[:, :512] = unit(x[:, :512])
        return x

    return (
        emb(2672),
        emb(2672),
        torch.randn(n, 27, 1080, device=device),
        torch.randn(n, 27, 1080, device=device),
        emb(1536),
        emb(1536),
        torch.randn(n, 4, 512, device=device),
    )


class TestView(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1194)
        self.x = fake()
        self.net = DualView(
            {
                "drop": 0.25,
                "power": 0.5,
                "windows": True,
                "attend": True,
                "temperature": 38.0,
                "prior": 0.75,
                "consistency": 1.0,
            }
        )
        self.net.initialize(self.x)
        labels = torch.arange(12).view(-1, 1).repeat(1, 2)
        opt = torch.optim.AdamW(self.net.parameters(), lr=5e-4)
        for i in range(2):
            opt.zero_grad()
            loss = self.net(self.x, labels)
            loss.backward()
            opt.step()
        self.net.eval()

    def test_other_scans_cannot_change_score(self):
        z, y = encode(self.net, self.x)
        zi, yi = encode(self.net, [x[:1] for x in self.x])
        torch.testing.assert_close(z[0], zi[0], atol=2e-6, rtol=1e-4)
        torch.testing.assert_close(y[0], yi[0], atol=2e-6, rtol=1e-4)

    def test_symmetry_and_both_views(self):
        a, b, l, r = self.x[:4]
        x = self.net.encode_image(a, b, l, r)[0]
        y = self.net.encode_image(b, a, r, l)[0]
        torch.testing.assert_close(x, y)
        z = self.net.encode_image(a, b, l, r.roll(1, 0))[0]
        self.assertGreater((z - x).abs().max().item(), 1e-6)
        att = CrossView.attend(l, r)
        self.assertFalse(torch.allclose(att, CrossView.attend(l, r.roll(1, 0))))
        self.assertGreater(
            self.net.local.regions.project[-1].weight.grad.abs().sum(), 0.0
        )

    def test_eval_uses_english_and_three_fixed_windows_only(self):
        x = list(self.x)
        before = encode(self.net, x)[1]
        x[5].zero_()
        x[6][:, 3].zero_()
        torch.testing.assert_close(before, encode(self.net, x)[1])
        x[6][:, 0].zero_()
        self.assertFalse(torch.allclose(before, encode(self.net, x)[1]))

    def test_extra_records_use_spanish_only(self):
        net = DualView(dict(self.net.cfg, extra_spanish=True))
        net.initialize(self.x, 9)
        net.eval()
        labels = torch.arange(12).view(-1, 1).repeat(1, 2)
        labels[9:, 0] = -1
        original = net(self.x, labels)
        self.x[4][9:] = float("nan")
        self.x[6][9:] = float("nan")
        torch.testing.assert_close(original, net(self.x, labels))
        self.x[5][9:] = 0.0
        self.assertFalse(torch.allclose(original, net(self.x, labels)))

    def test_repeatable_training_view(self):
        data = torch.randn(26, 32, 20) * 40
        y = augment_ct(data, 12)
        self.assertEqual(y.shape, data.shape)
        torch.testing.assert_close(y, augment_ct(data, 12))
        self.assertFalse(torch.allclose(y, augment_ct(data, 709)))

    def test_region_order_and_cls_exclusion(self):
        x = torch.randn(28, 1080)
        torch.testing.assert_close(regions(x, [3, 3, 3]), x[1:])
        self.assertEqual(regions(x[:13], [2, 2, 3]).shape, (27, 1080))


if __name__ == "__main__":
    unittest.main()
