"""Repeat training on the same 25 archives. Validation only, no test scoring."""
import argparse
import os
from pathlib import Path
import torch

import pilot25 as experiment


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=experiment.MODES)
    p.add_argument('seed', type=int, choices=(1195, 1196))
    for item in ['data', 'cache', 'text', 'output']:
        p.add_argument(item, type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--receipts', type=Path)
    p.add_argument('--device', type=torch.device, default=torch.device('cuda'))
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--resident', action='store_true')
    args = p.parse_args()
    groups, texts = experiment.split(args)
    # Keep the original patient split. Change only training stochasticity.
    experiment.SEED = args.seed
    args.output = args.output / str(args.seed)
    experiment.fit(args, groups[:2], texts)


if __name__ == '__main__':
    main()
