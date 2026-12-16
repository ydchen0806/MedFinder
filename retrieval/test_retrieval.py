import unittest

import torch

from adapter import RetrievalAdapter
from metrics import metrics, ranking, split_patients


class RetrievalTest(unittest.TestCase):
    def test_complete_gallery(self):
        x = torch.eye(12)
        s = metrics(x, x.roll(1, 0))
        self.assertEqual(s['i2t']['R@1'], 0)
        self.assertLess(s['i2t']['R@10'], 100)
        self.assertEqual(metrics(x, x)['t2i']['MnR'], 1)
        self.assertEqual(ranking(torch.zeros(4, 4))['MdR'], 2.5)
        with self.assertRaises(ValueError):
            ranking(torch.rand(3, 5))

    def test_no_patient_overlap(self):
        ids = [str(i // 3) for i in range(90)]
        splits = split_patients(ids)
        self.assertEqual(sorted(i for s in splits for i in s), list(range(90)))
        groups = [{ids[i] for i in s} for s in splits]
        self.assertEqual(sum(map(len, groups)), len(set(ids)))

    def test_separate_towers(self):
        a = RetrievalAdapter().eval()
        i, t = torch.randn(3, 512), torch.randn(7, 512)
        scores = a(i, t)
        self.assertEqual(scores.shape, (3, 7))
        torch.testing.assert_close(scores[:1], a(i[:1], t))


if __name__ == '__main__':
    unittest.main()
