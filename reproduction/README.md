# Reproducing CT and report retrieval

Use Python 3.10+ in a separate environment. Install the PyTorch build for your GPU and run the commands below from the reproduction directory. The original scripts and their historical dependencies are separate.

```bash
cd reproduction
python -m pip install -r requirements-retrieval.txt
python -m unittest test_retrieval
```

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

## Evaluate the 131-series 3D ViT pilot

[Download the pilot checkpoint and results](https://huggingface.co/cyd0806/MedFinder-BIMCV-R-ViT-Pilot131). This experiment uses the four smallest complete CT archives. We kept the patient assignments from the full split. There are 91 training, 10 validation and 30 test pairs, each from a different patient. The BiomedCLIP initialization at epoch 13 had the highest validation MRR of the three runs. The test gallery is small and retrieval is close to chance.

| Query | R@1 (%) | R@5 (%) | R@10 (%) | MRR |
|---|---:|---:|---:|---:|
| CT | 0.00 | 20.00 | 40.00 | 0.1262 |
| Report | 3.33 | 23.33 | 30.00 | 0.1385 |
| Random ranking, expected | 3.33 | 16.67 | 33.33 | 0.1332 |

Use this checkpoint to check the pipeline. One hit changes recall by 3.33 percentage points. The gallery size and cohort differ from the paper. For an exact code match, run the following commands with the scripts from this revision. The evaluation checks source and checkpoint hashes, prepares missing scans and compares the scores to the released metrics.

```bash
hf download cyd0806/BIMCV-R --repo-type dataset --revision 4f5b6099f0c75bfd1a9b9fa80d2048142ede1844 \
  'CT_5_4.zip' 'CT_6_4.zip' 'CT_10_4.zip' 'CT_2_4.zip' 'meta_1.zip' 'BIMCV-R.csv' --local-dir data
hf download cyd0806/MedFinder-BIMCV-R-ViT-Pilot131 model.safetensors config.json evaluation.json --local-dir pilot
python biomed.py data/meta_1.zip text.safetensors
python pilot131.py data cache text.safetensors pilot --eval-only
python pilot131.py data cache text.safetensors runs/pilot131
```

## Train a 3D ViT from the original CT volumes

This is a separate reimplementation of the paper's two-view training approach. The adapter checkpoint above is incompatible with this architecture. Full-scale training results and weights are pending.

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
* **Splits.** The default patient split orders distinct patient IDs by SHA-256 of the seed and ID. It gives 5,669 / 787 / 1,613 pairs with no patient overlap. The historical main_ddp.py row rule gives 5,648 / 807 / 1,614, with 553 patients common to train and test. The exact original run manifest is unavailable. Treat the row split as a reconstruction and report the two results separately.
* **Model.** Reorient to canonical axes, resize to 96 × 160 × 160 and retain CT values in an int16 cache. Train with intensity clipping, noise and spatial shifts. A 3D ViT encodes two views of a scan. Within-scan cross-attention and a pooled feature consistency term supplement symmetric contrastive loss. The frozen BiomedCLIP tower encodes four 100-word windows per report. Training samples one window. Evaluation averages three deterministic windows. The resizing, window cache, augmentation, attention and loss implementation are explicit choices for this reproduction.
* **Evaluation.** The code requires all volumes. Select on validation mean reciprocal rank, then evaluate on the full test gallery in both directions. Each pair has one diagonal target. Repeated reports can yield ties, resolved by candidate order. Ranks start at one. For smaller GPUs use `--arch small` or `--arch tiny` and reduce `--batch`. Record the settings with any reported score. This code covers paired retrieval, not the keyword precision experiment.

## Select a training configuration using validation data

Run the commands below after the CT and report preparation steps above. The search program uses the same retrieval model as medfinder.py. Each split has three runs of 30 epochs with a batch size of 32. The first starts from random weights. The other two start from the BiomedCLIP image encoder. The initialization sums the RGB kernel weights, spreads them over 16 slices, resizes the spatial position embeddings, adds small depth-dependent noise and loads the transformer weights. See BiomedCLIP-LICENSE.md for the upstream notice.

The third run restricts training to entries also listed in the top-level BIMCV-R.csv. The 551 omitted CTs share a single English translation despite 550 distinct original reports. Match by CT filename and check the two identifiers and English text. The filtered runs have 5,288 eligible training pairs for the patient split and 5,104 for the row split. This filter never changes the validation or test galleries.

```bash
python train_search.py data/meta_1.zip cache text.safetensors runs/search-patient --split patient
python train_search.py data/meta_1.zip cache text.safetensors runs/search-row --split row
python medfinder.py data/meta_1.zip cache text.safetensors runs/search-patient --split patient --batch 32 --eval-only
```

Only validation MRR determines the initialization and epoch. The chosen checkpoint is evaluated on the test gallery. The search writes all three validation scores to search.json, the chosen configuration to config.json and aggregate test results to evaluation.json. Use a separate directory for each split. Keep the original dataset revision [4f5b609](https://huggingface.co/datasets/cyd0806/BIMCV-R/tree/4f5b6099f0c75bfd1a9b9fa80d2048142ede1844) for reproducibility.

For research use only. No clinical validation. Cite [Chen et al.](https://arxiv.org/abs/2403.15992), [Claessens et al.](https://github.com/cclaess/SPECTRE), the [corrected feature release](https://huggingface.co/datasets/chn123/spectre-ctrate-bimcv-500-benchmarks) and [BiomedCLIP](https://arxiv.org/abs/2303.00915) as applicable.
