import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file
from train_search import digest

from boost import Heads
from probe import calibrate, metric
from score import scores


class Scoring(unittest.TestCase):
    def test_independent(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            model = "cache-bi-match-1194"
            (path / model).mkdir()
            f = path / model / "en.safetensors"
            save_file(Heads().state_dict(), str(f))
            cfg = dict(
                selection=dict(scales=["cache"], recipes=["bi"], alpha=0),
                seeds=[1194],
                models={model: dict(sha256=digest(f))},
            )
            (path / "locked.json").write_text(json.dumps(cfg))
            im = torch.randn(3, 2672)
            txt = torch.randn(7, 1536)
            all_scores = scores(path, dict(cache=im), txt)
            self.assertEqual(list(all_scores.shape), [3, 7])
            torch.testing.assert_close(scores(path, dict(cache=im[:1]), txt), all_scores[:1])
            with f.open("ab") as stream:
                stream.write(b"0")
            with self.assertRaises(ValueError):
                scores(path, dict(cache=im), txt)

    def test_permutation(self):
        s = torch.rand(21, 21)
        idx = torch.randperm(21)
        torch.testing.assert_close(
            calibrate(s[idx], 35), calibrate(s, 35)[idx], atol=1e-5, rtol=1e-5
        )
        self.assertEqual(metric(torch.eye(11))["i2t"]["R@1"], 100)


if __name__ == "__main__":
    unittest.main()
