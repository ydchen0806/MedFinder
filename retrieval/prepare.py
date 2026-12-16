"""Prepare BIMCV-R from the HF release. Only load CT voxels and English reports."""
import argparse
import csv
import gzip
import io
import os
from pathlib import Path
import zipfile

import numpy as np

SHAPE = (96, 160, 160)  # superior, anterior, right (increasing index)


def records(meta):
    with zipfile.ZipFile(meta) as z:
        name = 'curated_ct_report_path_En.csv'
        members = [m for m in z.infolist() if Path(m.filename).name == name]
        if len({(m.CRC, m.file_size) for m in members}) != 1:
            raise ValueError('Missing or ambiguous report table')
        with z.open(members[0]) as f:
            rows = list(csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig')))
    paths = [Path(r['path']).name for r in rows]
    assert len(rows) == len(set(paths)) == 8069
    assert all(r['Report_en'].strip() for r in rows)
    return rows


def preprocess(compressed):
    import nibabel as nib
    from scipy.ndimage import zoom
    image = nib.Nifti1Image.from_bytes(gzip.decompress(compressed))
    image = nib.as_closest_canonical(image)
    a = np.asarray(image.dataobj, dtype=np.float32).squeeze()
    if a.ndim != 3 or min(a.shape) < 2:
        raise ValueError(f'Unexpected shape {a.shape}')
    x = a.transpose(2, 1, 0)
    # Average within slice to limit aliasing in the 512x512 source scans.
    if min(x.shape[1:]) >= 320:
        d, h, w = x.shape
        x = x[:, :h//2*2, :w//2*2].reshape(d, h//2, 2, w//2, 2).mean((2,4))
    x = zoom(x, np.array(SHAPE) / x.shape, order=1, prefilter=False)
    if not np.isfinite(x).all() or x.std() < 1.0:
        raise ValueError('Invalid intensity values or constant volume')
    return np.rint(x.clip(-1024, 2048)).astype(np.int16)


def store(data, folder, i):
    arr = preprocess(data)
    tmp = folder / f'{i:04d}.tmp.npz'
    np.savez_compressed(tmp, ct=arr)
    tmp.replace(folder / f'{i:04d}.npz')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    index = {Path(r['path']).name: i for i, r in enumerate(records(args.data / 'meta_1.zip'))}
    args.output.mkdir(parents=True, exist_ok=True)
    seen = set()
    for path in sorted(args.data.glob('CT_*.zip')):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if not info.filename.endswith('.nii.gz'):
                    continue
                i = index[Path(info.filename).name]
                if i in seen:
                    raise ValueError(f'Duplicate row {i}')
                seen.add(i)
                if not (args.output / f'{i:04d}.npz').exists():
                    store(z.read(info), args.output, i)
        print(path.name, len(seen), flush=True)
    if len(seen) != len(index):
        raise ValueError(f'Found only {len(seen)}/{len(index)} volumes')


if __name__ == '__main__':
    main()
