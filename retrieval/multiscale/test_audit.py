import unittest

import numpy as np
import torch

from audit import paired_interval, ranks, summary
from metrics import ranking


class AuditTest(unittest.TestCase):
    def test_stable_ties_and_reverse_direction(self):
        matrix = torch.randint(0, 4, (47, 47), generator=torch.Generator().manual_seed(5))
        for s in (matrix, matrix.T, torch.zeros(12, 12), torch.eye(12)):
            self.assertEqual(summary(ranks(s)), ranking(s))

    def test_fixed_gallery_and_cluster_resampling(self):
        base = np.array([1, 11, 11, 1])
        trained = np.array([1, 1, 1, 1])
        delta = paired_interval(base, trained, ["a", "b", "b", "a"])
        self.assertEqual(delta, {"delta": 50.0, "ci95": [0.0, 100.0]})

    def test_invalid_matrix(self):
        for s in (torch.zeros(1, 2), torch.zeros(0, 0), torch.tensor([[float("nan")]])):
            with self.assertRaises(ValueError):
                ranks(s)


if __name__ == "__main__":
    unittest.main()
