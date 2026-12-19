# MedFinder Dual View on BIMCV-R

[Official heads](https://huggingface.co/cyd0806/MedFinder-DualView-BIMCV-R-2398) · [17-archive metrics](dual17_metrics.json) · [15-archive metrics](dual15_metrics.json) · [Full patient-split results for earlier models](../RESULTS.md)

## What changes in the model

We retain three parts of [MedFinder, MICCAI 2024](https://arxiv.org/abs/2403.15992). We sample continuous 100-word report windows, fuse two views of the same CT with cross-attention, and train with both consistency and image–text matching losses.

- **CT views.** One view uses the canonical low-resolution cache. The second uses physical resampling or a soft-tissue intensity transform at fixed resolution. The same frozen encoder processes each view. We pool contextual crop tokens into a 3 × 3 × 3 grid and apply bidirectional attention, channel gating and mean pooling within each scan.
- **Report features.** A frozen BiomedCLIP text tower provides the projected vector, CLS token and mean of non-special tokens in each window. Training samples a starting, middle, ending or random window. Evaluation averages the contributions of the three fixed windows and uses the complete English report representation from the adapted text encoder.
- **Training and scoring.** We learn residual heads on frozen representations. The objective combines squared view distance, symmetric contrastive loss with duplicate-report positives, and a penalty for drifting away from the pretrained embedding. Two view combinations and three seeds (1194, 3407, 8069) give six heads. We select epochs using [bidirectional validation recall and MRR](dual_fit.py), then average six cosine matrices. Scoring uses neither patient identifiers nor batch calibration.

The pretrained CT and adapted report encoders are from [Claessens et al.](https://arxiv.org/abs/2511.17209). See the [pinned assets](assets.json), [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), and [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224). Respect each provider's terms. Upstream data overlap has not been independently ruled out. The heads are for noncommercial research under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). No clinical validation.

## Results on a fixed 467-pair gallery

The [17 archives](dual17.json) contain 2,398 of the 8,069 pairs. We apply the patient split before selecting available scans. Both checkpoints use the same 467 test pairs from 405 patients. Each query independently ranks all 467 items of the opposite modality. One paired target counts per query and ties follow the metadata row order. The second run reuses the test set after an earlier measurement.

| Training archives | Direction | R@1 | R@5 | R@10 | MRR | Median rank | Mean rank |
|---|---|---:|---:|---:|---:|---:|---:|
| 17 | CT → report | 8.35 | 23.98 | **34.05** | 0.1664 | 25 | 78.74 |
| 17 | Report → CT | 7.71 | 23.13 | **33.40** | 0.1634 | 23 | 80.54 |
| 15 | CT → report | 6.85 | 21.84 | 31.91 | 0.1494 | 30 | 80.64 |
| 15 | Report → CT | 7.71 | 19.70 | 30.84 | 0.1543 | 25 | 81.88 |

Recall is a percentage. The 17-archive heads increase top-ten hits from 149 to 159 and from 144 to 156. The paired R@10 changes are +2.14 percentage points (95% interval −0.63 to +4.74) and +2.57 points (0.00 to +5.10). We resampled patients together with all their queries 3,000 times and held the gallery fixed. The intervals include zero and omit training and model-selection variation.

## Enlarging the report gallery to all 1,613 test reports

The same 467 CT queries now rank all 1,613 English test reports, including 1,146 additional candidates. This measures only CT → report. A full bidirectional test requires the other 1,146 CTs. Neither table establishes a gain over the published MICCAI benchmark.

| Training archives | CT queries | Reports | R@1 | R@5 | R@10 | Median rank | Mean rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | 467 | 1,613 | 3.43 | 11.35 | **18.84** | 83 | 271.28 |
| 15 | 467 | 1,613 | 3.64 | 10.28 | 16.27 | 97 | 276.74 |

## Verify the checkpoints without patient data

The [Hugging Face repository](https://huggingface.co/cyd0806/MedFinder-DualView-BIMCV-R-2398) contains both checkpoint sets and the [retrieval source](https://huggingface.co/cyd0806/MedFinder-DualView-BIMCV-R-2398/tree/main/retrieval). Run the following from the directory containing this guide. The first check uses only the Python standard library. It compares the validation locks, archive manifests and all 12 weight files with the published hashes.

```bash
hf download cyd0806/MedFinder-DualView-BIMCV-R-2398 --include 'train15/*' 'train17/*' --local-dir dual-weights
python verify_dual.py dual-weights
```

With the [Python dependencies](README.md#preparation) installed, run an optional CPU check. It scores two synthetic CT inputs against three synthetic reports, then checks that the first query gives the same scores on its own. This tests loading and inference without accessing the dataset or estimating retrieval accuracy.

```bash
export PYTHONPATH="$PWD:$PWD/.."
OMP_NUM_THREADS=2 python verify_dual.py dual-weights --smoke
```

## Prepare local inputs

Follow the [environment and frozen encoder setup](README.md#preparation). Run from this directory. Use an authorized copy of the pinned metadata, the CSV and the archives named in [dual17.json](dual17.json) in the parent data directory. Use a fresh feature directory for these runs. Keep all scans, reports and per-case embeddings private.

```bash
export PYTHONPATH="$PWD:$PWD/..:$PWD/vendor"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
python -m unittest test_dual test_multiscale test_audit test_retrieval
python prepare_plus.py --manifest dual17.json
mkdir -p features
python text_features.py
python clinical_windows.py
for scale in cache physical window
do
  python dual_extract.py --scale "$scale" --manifest dual17.json --include-test
done
```

The clinical window script accepts `--weights` pointing to a local BiomedCLIP directory with the tokenizer and checkpoint specified in [biomed.py](../biomed.py). For the reported runs, we extracted CTs incrementally in archive-size order, in two shards for most archives. Minor numerical variation is possible with different batches or hardware.

## Evaluate the released heads

Use the verified weights and the prepared features from the steps above.

```bash
python dual_release.py evaluate --archives 17 --out dual-weights/train17
python dual_release.py evaluate --archives 15 --out dual-weights/train15
```

The archive count selects the training manifest. Both commands evaluate the 17-archive test subset and the enlarged English gallery. Each checks the weight hashes, confirms that independent scoring matches paired scoring and writes metrics.json. For arbitrary gallery sizes, [scores](dual_release.py) takes the checkpoint directory, a dictionary of global and regional features for each view, English features and clinical windows. It returns a CT-by-report matrix.

## Train on prepared features

The [15-archive run](dual15.json) has 1,018 bilingual pairs, 102 Spanish-only pairs and 194 validation pairs. The [17-archive run](dual17.json) has 1,284 bilingual pairs, 114 Spanish-only pairs and 243 validation pairs. We exclude training items with inconsistent patient or session identifiers. The extra Spanish originals have a shared English translation, so they contribute only to the Spanish matching loss and image consistency. Both validation and test retrieval use English.

```bash
python dual_release.py train --archives 17 --out run17
python dual_release.py evaluate --archives 17 --out run17
```

For a new 40-archive run, prepare the local CTs and extract all three views with `full.json` in a fresh directory, then use `--archives 40` with a new output directory for training and evaluation. The two published checkpoints here cover the subsets above.
