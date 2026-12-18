# MedFinder on the full BIMCV-R patient split

[Multiscale weights and aggregate metrics](https://huggingface.co/cyd0806/MedFinder-Multiscale-BIMCV-R/tree/6349ed9b774ada5ff8dfecebdd784774ecb697ad) · [Dual-view ViT weights](https://huggingface.co/cyd0806/MedFinder-BIMCV-R-ViT) · [Evaluation guide](multiscale/README.md#run-released-weights) · [Data](https://huggingface.co/datasets/cyd0806/BIMCV-R)

The [dual-view extension](multiscale/DUAL_VIEW.md) has a separate 467-pair evaluation and a 467-query evaluation against all 1,613 English reports. The results below use the full patient split.

## Independent retrieval

We rank all 1,613 candidates for every query in both directions. Recall is a percentage. MRR is mean reciprocal rank. Ranks start at one. Each query has one paired target. Earlier CSV rows break ties. The 875-pair pilot gallery is a subset of this test set. Its scores and the [MICCAI benchmark](https://arxiv.org/abs/2403.15992) use different protocols.

| Model | Direction | R@1 | R@5 | R@10 | MRR | Median rank | Mean rank |
|---|---|---:|---:|---:|---:|---:|---:|
| Dual-view ViT · primary | CT → report | 0.87 | 2.73 | 5.64 | 0.0265 | 264.0 | 393.40 |
| Dual-view ViT · primary | Report → CT | 0.50 | 2.67 | 4.34 | 0.0238 | 259.0 | 395.83 |
| Frozen projections | CT → report | 2.29 | 6.26 | 9.73 | 0.0495 | 278.0 | 436.20 |
| Frozen projections | Report → CT | 1.98 | 5.46 | 8.68 | 0.0457 | 279.0 | 447.39 |
| MedFinder Multiscale | CT → report | 3.84 | 12.09 | 18.60 | 0.0891 | 93.0 | 257.38 |
| MedFinder Multiscale | Report → CT | 3.41 | 12.34 | 18.47 | 0.0861 | 88.0 | 273.60 |

## What the retrieval heads add

The frozen baseline averages cosine similarities of the original aligned embeddings across the same selected CT views. The fitted system uses the learned heads and the validation-selected scoring configuration. We resample the 1,068 test patients 3,000 times with replacement, keeping the gallery fixed and each patient's queries together. The paired change is in percentage points. The 95% intervals exclude training and model-selection uncertainty.

| Query → target | Top-10 hits | R@10 [95% interval] | Change vs frozen [95% interval] |
|---|---:|---:|---:|
| CT → report | 300 / 1,613 | 18.60% [16.53, 20.79] | +8.87 [+7.01, +10.87] |
| Report → CT | 298 / 1,613 | 18.47% [16.46, 20.55] | +9.80 [+7.99, +11.74] |

## Why the pilot and full scores differ

The full checkpoint retrieves more top-10 matches than the pilot checkpoint when both rank the same 875 pairs. Adding 738 candidates to each search makes the original queries harder. The second and third rows below change only the candidate pool. The final row also includes the additional queries.

| Checkpoint | Queries | Candidates | CT → report R@10 | Report → CT R@10 |
|---|---|---:|---:|---:|
| Pilot | Pilot (875) | 875 | 23.77% | 22.74% |
| Full | Pilot (875) | 875 | 24.91% | 26.17% |
| Full | Pilot (875) | 1,613 | 19.54% | 18.86% |
| Full | Additional (738) | 1,613 | 17.48% | 18.02% |
| Full | All (1,613) | 1,613 | 18.60% | 18.47% |

For the same 875 queries, changing the checkpoint gives paired differences of +1.14 [-0.80, +3.06] and +3.43 [+1.69, +5.22] percentage points in the two directions, respectively. With the full checkpoint fixed, expanding the gallery gives -5.37 [-6.91, -3.85] and -7.31 [-9.14, -5.64] points. Brackets show 95% patient-bootstrap intervals. The interval for the CT → report checkpoint difference includes zero. Both checkpoints were locked before this diagnostic.

To run [the comparison](multiscale/gallery.py), prepare all 40 archives and the full feature cache. From `retrieval/multiscale`, download the two weight sets and calculate the [aggregate results](multiscale/gallery.json).

```bash
hf download cyd0806/MedFinder-Multiscale-BIMCV-R --revision 6349ed9b774ada5ff8dfecebdd784774ecb697ad --local-dir full-release
hf download cyd0806/MedFinder-Multiscale-Pilot4371 --revision f7dd26152772c56bbe4ceae1c7ed73530688b2bf --local-dir pilot-release
python gallery.py --full full-release --pilot pilot-release --output comparison.json
```

## Split and checks

- All 40 archives passed SHA-256 verification. The curated metadata assigns 5,669 / 787 / 1,613 pairs to train, validation and test by patient. For the multiscale model, CSV membership and matching patient and session identifiers leave 4,321 eligible training pairs. We retain every validation and test pair.
- Multiscale training shares neither metadata patients nor filename subjects with either held-out set. Validation and test have disjoint metadata patients and one shared filename subject ID. We preserve the assignments. Overlap with external pretraining data remains unknown.
- The test gallery has 1,449 distinct English report strings. With only the 1,401 query rows whose English text appears once and all 1,613 candidates, CT → report and report → CT R@10 are 20.63% and 20.20%. This diagnostic changes the query population.
- Training uses English and Spanish reports. Scoring uses English only. The locked selection uses 6 heads, the cache and physical views, the bilingual `bi` recipe, seeds 1194, 3407 and 8069, and training-mean offset 0.0. Mean validation R@10 selects the configuration and MRR breaks ties. We reload the checkpoints and verify the direct metrics separately using [audit.py](multiscale/audit.py).

## Optional batch calibration

The batch method uses all unlabeled queries and candidates at once and assumes one-to-one pairing. The validation-selected temperature is 35. Use the independent scores above for single-query retrieval.

| Model | Direction | R@1 | R@5 | R@10 | MRR | Median rank | Mean rank |
|---|---|---:|---:|---:|---:|---:|---:|
| Multiscale · batch | CT → report | 3.78 | 13.14 | 19.59 | 0.0917 | 88.0 | 254.45 |
| Multiscale · batch | Report → CT | 4.03 | 11.59 | 18.91 | 0.0900 | 84.0 | 270.12 |

## Dual-view 3D ViT

The [ViT release](https://huggingface.co/cyd0806/MedFinder-BIMCV-R-ViT/tree/d641e1fa76cf9b8fc8cd1655c485620e7f3004cf) contains the primary checkpoint and two comparisons. Each uses frozen BiomedCLIP report embeddings. The primary image encoder starts from random weights. The run excludes 20 training scans with a filename subject present in a held-out set, leaving 5,649 eligible training pairs. Training lasts 30 epochs. Mean bidirectional validation MRR selects the epoch.

For each comparison we select among a random initialization, BiomedCLIP image initialization and the latter with CSV filtering. The **patient** comparison retains the metadata split without the additional filename exclusion. The **row** protocol uses 1,614 test pairs, with 553 patients common to training and test. The following scores describe those separate protocols.

| Model | Direction | R@1 | R@5 | R@10 | MRR | Median rank | Mean rank |
|---|---|---:|---:|---:|---:|---:|---:|
| ViT · patient comparison | CT → report | 0.62 | 2.42 | 3.97 | 0.0230 | 283.0 | 413.50 |
| ViT · patient comparison | Report → CT | 0.62 | 1.86 | 4.28 | 0.0226 | 264.0 | 396.96 |
| ViT · row comparison | CT → report | 0.25 | 1.61 | 2.23 | 0.0116 | 683.5 | 718.88 |
| ViT · row comparison | Report → CT | 0.19 | 1.55 | 2.29 | 0.0116 | 650.0 | 711.04 |

For non-commercial research. See the [encoder credits and limitations](multiscale/README.md#attribution-and-limitations) and terms in each release. These models have no clinical validation.
