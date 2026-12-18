# MedFinder Multiscale · CT and report retrieval

[Full retrieval weights](https://huggingface.co/cyd0806/MedFinder-Multiscale-BIMCV-R) · [Full results and protocols](../RESULTS.md) · [Evaluation commands](#run-released-weights)

The full release uses 6 learned retrieval heads on frozen image and report representations. On the 1,613-pair test gallery, direct R@10 is 18.60% for CT → report and 18.47% for report → CT. Obtain the frozen encoders and prepare the features first.

## Dual-view extension

[MedFinder Dual View](DUAL_VIEW.md) adds regional cross-attention, view consistency and clinical text windows. The [17-archive heads](https://huggingface.co/cyd0806/MedFinder-DualView-BIMCV-R-2398) achieve direct R@10 of 34.05% and 33.40% on 467 pairs. The same 467 CTs score 18.84% against 1,613 reports. See the separate [feature and evaluation commands](DUAL_VIEW.md#prepare-local-inputs).

## Pilot results

[Download the 4,371-pair pilot heads and the validation lock](https://huggingface.co/cyd0806/MedFinder-Multiscale-Pilot4371). This official extension of [MedFinder](https://arxiv.org/abs/2403.15992) trains retrieval heads on frozen CT and report encoders pretrained by [Claessens et al.](https://arxiv.org/abs/2511.17209). The [earlier 3D ViT](../README.md) uses a different backbone. The pilot uses the same 875 paired test items and 688 test patients as the earlier experiment. This is a subset with a new patient split. It does not establish a full-dataset improvement over the paper.

| Test method | CT → English R@1 | R@5 | R@10 | English → CT R@1 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|---:|
| Earlier dual-view ViT | 0.34 | 1.71 | 4.23 | 0.23 | 2.63 | 4.23 |
| Multiscale, direct | 4.11 | 15.09 | 23.77 | 5.49 | 16.34 | 22.74 |
| Multiscale, batch calibration | 5.49 | 16.69 | 24.34 | 5.03 | 17.03 | 23.09 |

Recall is a percentage. Direct scores are the primary result. The optional batch method uses all unlabeled queries and candidates together with a one-to-one pairing assumption. For direct R@10, patient-bootstrap 95% intervals with a fixed gallery are 20.66–27.06% and 19.89–25.91%. These intervals omit model-selection and training variation.

## Preparation

Use a separate Python 3.12 environment with a CUDA build of PyTorch and a GPU with bfloat16 support. Run from this directory. The extraction job can require substantial host RAM, GPU memory and shared memory. Reduce the batch budget and worker count for smaller machines. Run the scripts with assertions enabled.

```bash
python -m pip install -r ../requirements-retrieval.txt 'transformers>=5.0,<6' timm==1.0.22
export PYTHONPATH="$PWD:$PWD/..:$PWD/vendor"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
python -m unittest test_multiscale test_retrieval test_audit
python assets.py
```

Review [assets.json](assets.json). The helper downloads pinned encoder source, weights and tokenizer files, including Python code imported from the vendor directory. It checks SHA-256 for every file. Review the upstream code before use. Obtain authorized access to [BIMCV-R](https://huggingface.co/datasets/cyd0806/BIMCV-R) at revision `4f5b6099f0c75bfd1a9b9fa80d2048142ede1844`. Place `meta_1.zip`, `BIMCV-R.csv` and the CT archives in `../data`. Choose [25 archives](../pilot25_archives.json) for the pilot or [all 40 archives](full.json) for the full patient split. Set the manifest before preparing or extracting any features. Use a fresh cache and run directory. Keep inputs, embeddings and caches private.

```bash
manifest=full.json  # for the pilot, use manifest=../pilot25_archives.json
python prepare_plus.py --manifest "$manifest"
python text_features.py
for scale in cache physical small
do
  python extract.py --scale "$scale" --manifest "$manifest" --include-test
done
```

The physical view uses RAS orientation and nominal spacing of 0.5 × 0.5 × 1 mm. It attempts an alternate affine or a field-of-view correction when header spacings are implausible. A 512 × 512 × 256 resize is the fallback. Each axis retains up to six centered tiles. The cache and small views use a canonical 96 × 160 × 160 volume from [prepare.py](../prepare.py), then resize to 384 × 384 × 256 or 256 × 256 × 192 in RAS order. Each view clips CT intensities to [−1,000, 1,000] HU. The input to each head concatenates the normalized SigLIP projection with the frozen hidden features. The text encoder uses the last valid token with a 1,024-token limit.

## Run released weights

Use a separate directory for each release. After preparation with `manifest=full.json`, evaluate the full checkpoint using the commands below. The lock selects cache, physical views and a training-mean offset coefficient of 0.0. The evaluation command computes the required reference features from training rows.

```bash
hf download cyd0806/MedFinder-Multiscale-BIMCV-R --revision 6349ed9b774ada5ff8dfecebdd784774ecb697ad --local-dir full-release
python ensemble.py test --manifest full.json --out full-release --lock full-release/locked.json
python audit.py --manifest full.json --release full-release --output full-check.json
```

For the pilot, prepare with `manifest=../pilot25_archives.json` and use a separate directory.

```bash
manifest=../pilot25_archives.json
hf download cyd0806/MedFinder-Multiscale-Pilot4371 --local-dir released
python ensemble.py test --manifest "$manifest" --out released --lock released/locked.json
python audit.py --manifest "$manifest" --release released --output check.json
```

The test command checks the model hashes and verifies the saved scores exactly. Floating-point changes across hardware and library versions can change individual ranks. Use [score.py](score.py) for direct rankings without the exact-reload check. The pilot needs only the cache and physical views for inference. This example ranks seven report candidates for two scans using arbitrary row indices from a prepared feature directory. Substitute indices present in your cache.

```python
from pathlib import Path
from probe import images, language
from score import scores

root = Path("features")
idx = sorted(int(p.stem) for p in (root / "cache").glob("????.npz"))
scans = {s: images(root / s, idx[:2]) for s in ("cache", "physical")}
reports = language(root, "en", idx[:7])
similarity = scores("released", scans, reports)
print(similarity.argsort(dim=1, descending=True))
```

## Verify the retrieval scores

[The independent check](audit.py) uses the public scoring function and counts how many candidates outrank the target, including earlier ties. It checks R@1, R@5, R@10, median rank, mean rank and MRR against `test.json` in both directions. Run with assertions enabled and give each run a new output filename.

The frozen baseline averages cosine similarities from the same selected CT views before fitting any heads. We compare both methods on the same queries and candidates, resampling patients jointly 3,000 times for the paired 95% intervals. In the 875-pair pilot, CT → report R@10 increased from 14.29% to 23.77% (+9.49 percentage points, 95% interval +6.74 to +12.39). Report → CT rose from 14.17% to 22.74% (+8.57 points, +5.85 to +11.42).

The primary result includes all queries, including duplicate English reports. A sensitivity check restricts only the query rows to those whose English text occurs exactly once in the test set. Every candidate remains in the gallery. All outputs are aggregate statistics.

## Train and select

For a full run, start with all 40 archives, set `manifest=full.json` before preparation and use a new run directory. The full patient split has 5,669 / 787 / 1,613 pairs before training filters and 4,321 eligible training pairs. Patient assignments use the deterministic hash split in [metrics.py](../metrics.py). The full test set spans 1,068 metadata patients and 1,449 distinct English strings. Training has no patient or filename-subject overlap with validation or test. Validation and test have disjoint metadata patient IDs but one shared filename subject ID. We retain the original assignments.

```bash
for scale in cache physical small
do
  python boost.py --scale "$scale" --out run --manifest "$manifest" \
      --filter match --recipe bi raw --seed 1194 3407 8069
done
python ensemble.py select --manifest "$manifest" --out run --lock run/locked.json
python ensemble.py validate --manifest "$manifest" --out run --lock run/locked.json
python ensemble.py test --manifest "$manifest" --out run --lock run/locked.json
```

For the pilot, 3,044 training pairs become 2,839 after filtering by top-level CSV membership and 2,326 after checking patient and session identifiers against the CT filename. Differences can arise from dataset naming conventions. We retain all 452 validation and 875 test pairs. Training IDs are disjoint from both held-out sets by metadata patient and filename subject. Supervision uses Spanish and English separately with shared heads. Exact duplicates within a training batch receive a multi-positive loss. Evaluation uses English only, one paired target per query, and stable CSV-order ties. There are 803 unique English strings among the 875 test rows.

Both recipes use two residual MLPs. They differ in feature standardization, dropout and learning rate. Each seed selects its epoch by bidirectional validation R@10 after batch calibration at 35. The final search averages three seeds per recipe, then compares combinations of scales, recipes and training-mean offsets using independent validation scores. Mean bidirectional R@10 is primary and mean MRR breaks ties. The pilot selected the bi recipe on cache and physical views with zero offset, reaching 36.06% and 34.73% validation R@10. The optional batch temperature is chosen separately on validation. The lock and hashes precede test scoring. The pilot and full study share patients within corresponding splits, so the full evaluation includes the pilot test subset.

## Attribution and limitations

Cite [Chen et al.](https://arxiv.org/abs/2403.15992), [Claessens et al.](https://arxiv.org/abs/2511.17209) for the [pretrained CT and text encoders](assets.json) and [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B). The released heads are available for noncommercial research under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Respect each upstream component's terms. Pretraining overlap has not been independently ruled out. No clinical validation.
