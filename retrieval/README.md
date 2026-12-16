# Official MedFinder training and evaluation

Use Python 3.10+ in a separate environment. Install the PyTorch build for your GPU and run the commands below from the retrieval directory. The original scripts and their historical dependencies are separate.

```bash
cd retrieval
python -m pip install -r requirements-retrieval.txt
python -m unittest test_retrieval
```

## Train a 3D ViT from the original CT volumes

Our [MICCAI 2024 method](https://arxiv.org/abs/2403.15992) uses two augmented CT views and frozen BiomedCLIP text features. The default 3D ViT-Base starts with random visual weights. BiomedCLIP visual initialization is an optional experiment.

Download all 40 CT archives and the metadata file. Allow about 705 GB for the release plus space for the cache. Run the text step on a GPU with internet access or pass `--weights` pointing at a local snapshot of [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/tree/9f341de24bfb00180f1b847274256e9b65a3a32e). The tokenizer and checkpoint must be from that revision.

```bash
hf download cyd0806/BIMCV-R --repo-type dataset --revision 4f5b6099f0c75bfd1a9b9fa80d2048142ede1844 --local-dir data
python prepare.py data cache
python biomed.py data/meta_1.zip text.safetensors
python medfinder.py data/meta_1.zip cache text.safetensors runs/patient --split patient --arch base
python medfinder.py data/meta_1.zip cache text.safetensors runs/patient --split patient --arch base --eval-only
python medfinder.py data/meta_1.zip cache text.safetensors runs/row --split row --arch base
```

* **Data.** The 8,069 unique filenames in the 40 archives match the curated English CSV inside meta_1.zip. Use this table in its stored order. The top-level BIMCV-R.csv has 7,518 rows. Do not interchange their row indices. Keep the scan cache, reports and text features private.
* **Splits.** The default patient split orders distinct patient IDs by SHA-256 of the seed and ID. It gives 5,669 / 787 / 1,613 pairs with no patient overlap. The historical main_ddp.py row rule gives 5,648 / 807 / 1,614, with 553 patients common to train and test. These are the split definitions for this release. Report results separately and include the gallery size.
* **Model.** Reorient to canonical axes, resize to 96 × 160 × 160 and retain CT values in an int16 cache. Train with intensity clipping, noise and spatial shifts. A 3D ViT encodes two views of a scan. Within-scan cross-attention and a pooled feature consistency term supplement symmetric contrastive loss. The frozen BiomedCLIP tower encodes four 100-word windows per report. Training samples one window. Evaluation averages three deterministic windows. This release uses token-level cross-attention within each scan and mean pooling. We report these settings separately from the published benchmark.
* **Evaluation.** The code requires all volumes. Select on validation mean reciprocal rank, then evaluate on the full test gallery in both directions. Each pair has one diagonal target. Repeated reports can yield ties, resolved by candidate order. Ranks start at one. For smaller GPUs use `--arch small` or `--arch tiny` and reduce `--batch`. Record the settings with any reported score. This code covers paired retrieval, not the keyword precision experiment.

## Select a training configuration using validation data

Run the commands below after the CT and report preparation steps above. The search program uses the same retrieval model as medfinder.py. Each split has three runs of 30 epochs with a batch size of 32. The first starts from random weights. The other two start from the BiomedCLIP image encoder. The initialization sums the RGB kernel weights, spreads them over 16 slices, resizes the spatial position embeddings, adds small depth-dependent noise and loads the transformer weights. See BiomedCLIP-LICENSE.md for the upstream notice.

The third run restricts training to entries also listed in the top-level BIMCV-R.csv. The 551 omitted CTs share a single English translation despite 550 distinct original reports. Match by CT filename and check the two identifiers and English text. The filtered runs have 5,288 eligible training pairs for the patient split and 5,104 for the row split. This filter never changes the validation or test galleries.

```bash
python train_search.py data/meta_1.zip cache text.safetensors runs/search-patient --split patient
python train_search.py data/meta_1.zip cache text.safetensors runs/search-row --split row
python medfinder.py data/meta_1.zip cache text.safetensors runs/search-patient --split patient --batch 32 --eval-only
```

Only validation MRR determines the initialization and epoch. The chosen checkpoint is evaluated on the test gallery. The search writes all three validation scores to search.json, the chosen configuration to config.json and aggregate test results to evaluation.json. Use a separate directory for each split. Keep the original dataset revision [4f5b609](https://huggingface.co/datasets/cyd0806/BIMCV-R/tree/4f5b6099f0c75bfd1a9b9fa80d2048142ede1844) to keep the data and cached features aligned.

## Train on a snapshot of the CT cache

Use this optional workflow to train while the complete archive collection is being prepared. Each run records the integer indices of the available scans locally. Use a dedicated cache for the pinned dataset revision. Training uses two views throughout. Only training pairs are filtered. The scratch and warm runs exclude filename subjects appearing in either held-out group. The strict run additionally checks CSV membership and agreement between the filename and the two metadata identifiers.

```bash
for action in snapshot scratch warm strict lock test
do
  python current.py "$action" data/meta_1.zip cache text.safetensors runs/snapshot --epochs 16
done
```

The snapshot runner keeps the training and validation scans on a single GPU. It requires sufficient GPU and host memory. The three runs share the same validation and test sets. Validation mean bidirectional MRR selects the checkpoint before the test set is scored. Run the test action again to check the saved metrics. Keep the local index manifest private.

## Compare single and dual views on 25 archives

[Download the dual-view checkpoint, training curves and scores](https://huggingface.co/cyd0806/MedFinder-BIMCV-R-ViT-Pilot4371). This pilot uses the 25 smallest complete BIMCV-R CT archives, totalling 4,371 pairs. It includes the earlier four-archive pilot. We kept the full patient assignments. We excluded 205 training pairs absent from the top-level CSV and retained all validation and test pairs. The resulting training, validation and test sets have 2,839, 452 and 875 pairs from 2,229, 351 and 688 patients respectively, with no patient overlap.

The single-view model encodes one augmented volume and uses a symmetric contrastive loss. The dual-view model adds a second augmentation, within-scan cross-attention and a consistency loss. Both used BiomedCLIP initialization, the same shuffled batches of 32 and eight epochs. We selected the variant and epoch by mean bidirectional validation MRR. Both use one CT view at inference.

| Variant | Epoch | Validation MRR | CT → report R@10 | Report → CT R@10 |
|---|---:|---:|---:|---:|
| Before fine-tuning | 0 | 0.02171 | 3.32% | 4.65% |
| Single view | 6 | 0.03786 | 7.08% | 7.74% |
| Dual view | 4 | 0.04239 | 6.86% | 7.74% |

For the selected checkpoints, the validation MRR difference was +0.00453. The paired 95% patient-bootstrap interval from −0.00476 to +0.01387 includes zero. The interval uses a fixed gallery and does not capture model selection or training-seed variation. These results leave the architecture comparison open.

Only the dual-view checkpoint from epoch 4 was evaluated on the 875-pair test gallery. Mean bidirectional test MRR was 0.02019. The test set contains 803 distinct English reports. Ties follow metadata order. This cohort differs from the original paper and cannot support claims of improvement over its results.

| Query → target | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| CT → report | 0.34% | 1.71% | 4.23% | 0.02046 |
| Report → CT | 0.23% | 2.63% | 4.23% | 0.01992 |
| Random ranking, expected | 0.11% | 0.57% | 1.14% | 0.00840 |

Accept the [dataset conditions](https://huggingface.co/datasets/cyd0806/BIMCV-R) and sign in using `hf auth login`. Run the following from this directory in Bash. The dataset subset requires about 383 GB plus cache space. Each invocation checks the 25 archive hashes. The `--resident` option keeps input images on the GPU. Omit it to use host memory for CTs. The script verifies preprocessing metadata, source hashes and checkpoint integrity. Floating-point differences can slightly change close ranks across environments.

```bash
archives=$(python -c 'import json; print(" ".join(json.load(open("pilot25_archives.json"))))')
hf download cyd0806/BIMCV-R $archives meta_1.zip BIMCV-R.csv --repo-type dataset --revision 4f5b6099f0c75bfd1a9b9fa80d2048142ede1844 --local-dir data
python biomed.py data/meta_1.zip text.safetensors
hf download cyd0806/MedFinder-BIMCV-R-ViT-Pilot4371 model.safetensors config.json search.json evaluation.json --local-dir released25
python pilot25.py check data cache text.safetensors released25 --resident
python pilot25_stats.py data cache text.safetensors released25 --resident
```

To retrain, use a fresh output directory. Run both variants before selecting. The statistics script computes the paired validation interval when both checkpoints are present.

```bash
python pilot25.py single data cache text.safetensors runs/pilot25 --resident
python pilot25.py dual data cache text.safetensors runs/pilot25 --resident
python pilot25.py select data cache text.safetensors runs/pilot25 --resident
python pilot25.py check data cache text.safetensors runs/pilot25 --resident
python pilot25_stats.py data cache text.safetensors runs/pilot25 --resident
```

### Vary the training seed

The released checkpoint and test values above use the original run with training seed 1194. We followed it with two validation-only repeats. All three use the same patient assignments. Each cell reports the highest validation MRR across eight epochs. The small number of seeds limits any conclusion about generalization. See [per-epoch validation results](pilot25_validation.json).

| Training seed | Single view | Dual view | Dual minus single |
|---|---:|---:|---:|
| 1194 | 0.03786 | 0.04239 | +0.00453 |
| 1195 | 0.04275 | 0.04347 | +0.00072 |
| 1196 | 0.04034 | 0.03967 | -0.00067 |
| Three-run mean | 0.04032 | 0.04185 | +0.00153 |

Run the validation-only repeats with the same data, cache and text features.

```bash
for seed in 1195 1196; do
  for mode in single dual; do
    python pilot25_seeds.py "$mode" "$seed" data cache text.safetensors runs/repeats --resident
  done
done
```

## Evaluate the 131-series 3D ViT pilot

[Download the pilot checkpoint and results](https://huggingface.co/cyd0806/MedFinder-BIMCV-R-ViT-Pilot131). This experiment uses the four smallest complete CT archives. We kept the patient assignments from the full split. There are 91 training, 10 validation and 30 test pairs, each from a different patient. The BiomedCLIP initialization at epoch 13 had the highest validation MRR of the three runs. The test gallery is small and retrieval is close to chance.

| Query | R@1 (%) | R@5 (%) | R@10 (%) | MRR |
|---|---:|---:|---:|---:|
| CT | 0.00 | 20.00 | 40.00 | 0.1262 |
| Report | 3.33 | 23.33 | 30.00 | 0.1385 |
| Random ranking, expected | 3.33 | 16.67 | 33.33 | 0.1332 |

Use this checkpoint to check the pipeline. One hit changes recall by 3.33 percentage points. The gallery size and cohort differ from the paper. For an exact code match, run the following commands with the scripts provided here. The evaluation checks source and checkpoint hashes, prepares missing scans and compares the scores to the released metrics.

```bash
hf download cyd0806/BIMCV-R --repo-type dataset --revision 4f5b6099f0c75bfd1a9b9fa80d2048142ede1844 \
  'CT_5_4.zip' 'CT_6_4.zip' 'CT_10_4.zip' 'CT_2_4.zip' 'meta_1.zip' 'BIMCV-R.csv' --local-dir data
hf download cyd0806/MedFinder-BIMCV-R-ViT-Pilot131 model.safetensors config.json evaluation.json --local-dir pilot
python biomed.py data/meta_1.zip text.safetensors
python pilot131.py data cache text.safetensors pilot --eval-only
python pilot131.py data cache text.safetensors runs/pilot131
```

## Additional model · Multiscale retrieval with frozen SPECTRE encoders

[Code, preparation and evaluation](multiscale/README.md) · [Download the six retrieval heads](https://huggingface.co/cyd0806/MedFinder-Multiscale-Pilot4371)

On the same 875-pair pilot test gallery as the dual-view ViT above, the new model retrieves the correct English report in the first ten for 208 of 875 CT queries (23.77%). In the reverse direction it retrieves the correct CT for 199 of 875 queries (22.74%). The model uses bilingual training and English-only evaluation. It changes the backbone, training filter and number of views. This subset cannot establish a full-dataset comparison with the original paper.

## Start with the released adapter

[Download the weights and model card](https://huggingface.co/cyd0806/MedFinder-SPECTRE-Adapter). This experiment trains two 512-dimensional residual projections with symmetric contrastive loss on a subset of BIMCV-R. It requires SPECTRE-Large image and text **SigLIP projections**. It cannot encode a raw CT or a string. The [model card](https://huggingface.co/cyd0806/MedFinder-SPECTRE-Adapter) includes an inference example.

Accept the [BIMCV-R conditions](https://huggingface.co/datasets/cyd0806/BIMCV-R) for non-commercial academic research. Access is automatic. No email is required. Authenticate with `hf auth login` and use these commands to evaluate the released weights or retrain them.

```bash
hf download cyd0806/BIMCV-R meta_1.zip --repo-type dataset --local-dir data
hf download chn123/spectre-ctrate-bimcv-500-benchmarks \
  v5_corrected_spectre/spectre_bimcv_317_v5_embeddings.npz --repo-type dataset \
  --revision 32a63a79bdfb491df8185b25259f129729ec9c5a --local-dir data
hf download cyd0806/MedFinder-SPECTRE-Adapter model.safetensors --local-dir released
FEATURES=data/v5_corrected_spectre/spectre_bimcv_317_v5_embeddings.npz
python adapter.py "$FEATURES" data/meta_1.zip released --evaluate
python adapter.py "$FEATURES" data/meta_1.zip runs/adapter
```

The [corrected feature set](https://huggingface.co/datasets/chn123/spectre-ctrate-bimcv-500-benchmarks) covers 317 series from 315 patients. Split by patient into 221 training, 32 validation and 64 test pairs. Choose learning rate and step by mean validation MRR. Each direction ranks all 64 test candidates. Chance R@10 is 15.625%. One query changes recall by 1.56 percentage points.

| Query | Model | R@1 (%) | R@5 (%) | R@10 (%) | Median rank | Mean rank | MRR |
|---|---|---:|---:|---:|---:|---:|---:|
| Report | Frozen SPECTRE | 14.06 | 42.19 | 56.25 | 9 | 15.47 | 0.262 |
| Report | Adapter | 17.19 | 43.75 | 59.38 | 6 | 14.00 | 0.300 |
| CT | Frozen SPECTRE | 23.44 | 42.19 | 60.94 | 8 | 15.34 | 0.331 |
| CT | Adapter | 21.88 | 50.00 | 59.38 | 5.5 | 14.13 | 0.345 |

The adapted model improves reciprocal rank in both directions. For CT queries, R@1 and R@10 each lose one hit. The cohort, encoders and gallery size differ from the [MICCAI 2024 paper](https://arxiv.org/abs/2403.15992). This pilot does not establish a gain over the paper. The feature source documents geometry limitations. Pretraining overlap is unknown.

For research use only. No clinical validation. Cite [Chen et al.](https://arxiv.org/abs/2403.15992), [Claessens et al.](https://github.com/cclaess/SPECTRE), the [corrected feature release](https://huggingface.co/datasets/chn123/spectre-ctrate-bimcv-500-benchmarks) and [BiomedCLIP](https://arxiv.org/abs/2303.00915) as applicable.
