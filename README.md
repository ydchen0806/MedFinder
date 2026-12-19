# MedFinder

Official code and checkpoints for **[BIMCV-R: A Landmark Dataset for 3D CT Text-Image Retrieval](https://link.springer.com/chapter/10.1007/978-3-031-72120-5_12)**, MICCAI 2024.

[Paper](https://arxiv.org/abs/2403.15992) · [Dataset](https://huggingface.co/datasets/cyd0806/BIMCV-R) · [Training and evaluation](retrieval/README.md) · [Multiscale weights](https://huggingface.co/cyd0806/MedFinder-Multiscale-BIMCV-R)

MedFinder retrieves English radiology reports from 3D CT scans and finds scans that match a report. Our MICCAI method combines two augmented views of a scan through cross-attention and aligns the CT representation with a frozen BiomedCLIP text encoder.

## Official checkpoints

For the dual-view method, start with the [3D ViT training guide](retrieval/README.md#train-a-3d-vit-from-the-original-ct-volumes). For our newer **MedFinder Multiscale** model, follow the [feature extraction and scoring guide](retrieval/multiscale/README.md). For the full release, we trained 6 retrieval heads on frozen, externally pretrained CT and text encoders. Download the encoders separately using the [asset manifest](retrieval/multiscale/assets.json).

### Full BIMCV-R results

The full release covers all 8,069 CT–report pairs. Each of the 1,613 held-out queries ranks every candidate in the opposite modality. We report independent retrieval with one paired target per query. Recall is the percentage of queries whose target ranks within the first K.

| Weights | CT → report R@10 | Report → CT R@10 | CT → report R@1 | Report → CT R@1 |
|---|---:|---:|---:|---:|
| [MedFinder Multiscale](https://huggingface.co/cyd0806/MedFinder-Multiscale-BIMCV-R) | 18.60% | 18.47% | 3.84% | 3.41% |
| [MedFinder dual-view 3D ViT](https://huggingface.co/cyd0806/MedFinder-BIMCV-R-ViT) | 5.64% | 4.34% | 0.87% | 0.50% |

[All metrics, protocols and uncertainty](retrieval/RESULTS.md) · [Prepare the data and run the full evaluation](retrieval/multiscale/README.md#run-released-weights)

### MedFinder Dual View · 17-archive evaluation

Our [dual-view extension](retrieval/multiscale/DUAL_VIEW.md) combines within-scan cross-attention, view consistency and continuous 100-word report sampling. [Download both checkpoint sets](https://huggingface.co/cyd0806/MedFinder-DualView-BIMCV-R-2398) or [verify the weights and run a CPU example without patient data](retrieval/multiscale/DUAL_VIEW.md#verify-the-checkpoints-without-patient-data).

| Training archives | CT → report R@10, 467 pairs | Report → CT R@10, 467 pairs | CT → report R@10, 467 CTs against 1,613 reports |
|---|---:|---:|---:|
| 17 | **34.05%** | **33.40%** | **18.84%** |
| 15 | 31.91% | 30.84% | 16.27% |

Both runs use the same 467 test CTs from 405 patients. The last column includes every English test report. These subset results use fewer queries than the full evaluation above.

### BIMCV-R pilot results

Both checkpoints use the same 875 held-out CT–report pairs from 688 patients. Each query ranks the entire gallery independently. R@10 is the percentage of queries with the paired item in the first ten results.

| Checkpoint | CT → report R@10 | Report → CT R@10 | Instructions |
|---|---:|---:|---|
| [MedFinder Multiscale](https://huggingface.co/cyd0806/MedFinder-Multiscale-Pilot4371) | **23.77%** | **22.74%** | [Run the six heads](retrieval/multiscale/README.md#run-released-weights) |
| [MedFinder dual-view 3D ViT](https://huggingface.co/cyd0806/MedFinder-BIMCV-R-ViT-Pilot4371) | 4.23% | 4.23% | [Train and evaluate](retrieval/README.md#compare-single-and-dual-views-on-25-archives) |

These runs cover 4,371 of the 8,069 BIMCV-R pairs. The encoders, training filters and number of views differ between runs. Report these pilot scores separately from the MICCAI benchmark.

For smaller experiments, see the [131-pair ViT checkpoint](https://huggingface.co/cyd0806/MedFinder-BIMCV-R-ViT-Pilot131) and the [317-series adapter](retrieval/README.md#start-with-the-released-adapter).

## Dataset access

[BIMCV-R on Hugging Face](https://huggingface.co/datasets/cyd0806/BIMCV-R) contains 8,069 CT volumes with paired reports and over two million slices. Sign in and accept the conditions for non-commercial academic research. Access is automatic and requires no email.

## Original training scripts

The following sections describe the scripts in the repository root. For the checkpoints above, use the [retrieval directory](retrieval/README.md) and its own requirements.

## Requirements

- torch>=1.12.0
- monai>=0.9.0
- transformers>=4.20.0
- nibabel>=3.2.0
- pandas>=1.3.0
- scikit-learn>=1.0.0
- wandb>=0.13.0
- tqdm

## Data Structure

The model is designed to work with the BIMCV-R dataset format, but can be adapted for other medical imaging datasets. The scripts expect this directory structure.

```plaintext
data_root/
├── CT*/
│   └── ct/
│       └── *.nii.gz (CT volume files)
└── meta/
    └── curated_ct_report_path_En.csv (Metadata with reports and file paths)
```


## Usage

### Training

```bash
# Single-node multi-GPU training
torchrun --nproc_per_node=8 --master_port=12345 main_ddp.py \
    --data_root /path/to/dataset \
    --output_dir /path/to/save/model \
    --backbone resnet50 \
    --batch_size 4 \
    --epochs 20 \
    --lr 1e-4 \
    --alpha 1.0 \
    --use_amp \
    --use_wandb \
    --seed 42
```

## Evaluation
```bash
torchrun --nproc_per_node=8 --master_port=12346 main_ddp.py \
    --data_root /path/to/dataset \
    --output_dir /path/to/evaluation/results \
    --backbone resnet50 \
    --batch_size 2 \
    --eval_only \
    --model_path /path/to/best_model.pt \
    --use_amp \
    --use_wandb \
    --seed 42
```

## Command Line Arguments

| Argument         | Type   | Default                                | Description                                       |
|-----------------|--------|----------------------------------------|---------------------------------------------------|
| `--data_root`   | str    | `/h3cstore_ns/CT_data/CT_retrieval`    | Root directory of dataset                        |
| `--output_dir`  | str    | `output`                               | Directory to save models and results             |
| `--backbone`    | str    | `resnet50`                             | Visual encoder backbone (`resnet50` or `vit`)    |
| `--batch_size`  | int    | `2`                                    | Batch size per GPU                               |
| `--epochs`      | int    | `30`                                   | Number of training epochs                        |
| `--lr`          | float  | `1e-4`                                 | Learning rate                                    |
| `--alpha`       | float  | `1.0`                                  | Weight for similarity loss                       |
| `--seed`        | int    | `42`                                   | Random seed for training                 |
| `--eval_only`   | flag   | `-`                                    | Run only evaluation (no training)               |
| `--model_path`  | str    | `None`                                 | Path to pretrained model for evaluation         |
| `--use_amp`     | flag   | `False`                                | Use automatic mixed precision                   |
| `--use_wandb`   | flag   | `True`                                 | Use Weights & Biases for logging                |
| `--wandb_project` | str  | `MedFinder`                            | Weights & Biases project name                   |
| `--wandb_name`  | str    | `run_name`                             | Weights & Biases run name                       |

## Model architecture in the original scripts

The original scripts use three components.

- **Visual Encoder**: Processes 3D medical images using either **ResNet50** or **Vision Transformer**  
- **Text Encoder**: Processes medical reports using **BioBERT**  
- **Cross-Attention Module**: Enhances feature representations by combining information from multiple augmented views  

The model is trained using a combination of **MSE loss** for view consistency and **contrastive loss** for cross-modal alignment.

## Evaluation Metrics

The model is evaluated using standard retrieval metrics:

- **R@K**: Recall at K (K=1, 5, 10)  
- **MdR**: Median Rank  
- **MnR**: Mean Rank  

Metrics are computed in both directions: **text-to-image** and **image-to-text**.

## Citation
If you use this code in your research, please cite:

### BibTeX
```bibtex
@inproceedings{chen2024bimcv,
  title={Bimcv-r: A landmark dataset for 3d ct text-image retrieval},
  author={Chen, Yinda and Liu, Che and Liu, Xiaoyu and Arcucci, Rossella and Xiong, Zhiwei},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages={124--134},
  year={2024},
  organization={Springer}
}
```
## Contact
For any questions or issues, please contact:  

📧 **[`cyd0806@mail.ustc.edu.cn`](mailto:cyd0806@mail.ustc.edu.cn)**
