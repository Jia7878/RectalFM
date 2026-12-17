# RectalFM

**[Project website](https://rectalfm.mysticbaron32.chatgpt.site/)** · [arXiv](https://arxiv.org/abs/2612.23765v1) · [Paper PDF](https://arxiv.org/pdf/2612.23765v1) · [BibTeX](https://rectalfm.mysticbaron32.chatgpt.site/rectalfm.bib)

*A multi-sequence MRI foundation model for rectal cancer assessment*  
Jia Yu, Qiong Ma, Liheng Liu et al. (2026)

Training and model-loading code for a multi-sequence rectal MRI foundation model. RectalFM combines a DINOv2 ViT-B/14 backbone, regional query pooling, and modality fusion to produce a 768-dimensional examination embedding. Axial T2 is required; sagittal T2, axial T1, and DWI are optional.

Pretraining combines report-derived supervision, image–text alignment, DINO self-distillation, and coverage-aware iBOT. Model selection uses a fixed validation objective over full and dropped-modality views.

## Installation

Use Python 3.10+ and the dependency versions in `requirements.txt`. Install a CUDA-compatible PyTorch build for GPU training, then install the package:

```bash
python -m pip install -e .
```

For training, place the Hugging Face model files for `facebook/dinov2-base` in `weights/dinov2-base` and `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` in `weights/biomedbert`, including the text tokenizer. Paths and hyperparameters are configured in `configs/train.json`.

## Training

The input is a JSONL manifest of preprocessed examinations. Each row contains `id`, `patient_id`, `split`, `text`, `labels`, `affine`, and `prepared`. Use disjoint patients for `pretrain_train` and `pretrain_val`; exclude downstream evaluation patients from both.

`prepared` maps each available modality (`t2_ax`, `t2_sag`, `t1_ax`, `dwi`) to:

| Field | Description |
| --- | --- |
| `volume` | Path to a normalized float16/float32 3D NumPy volume in [0, 1] |
| `coverage` | Path to its matching 3D coverage mask |
| `axis` | Slice axis, numbered 0–2 |
| `indices` | All valid slice indices, in anatomical order |
| `plane_spacing` | Voxel spacing in millimetres for the two remaining axes |

Volumes must already be aligned to axial T2, reoriented to RAS, resampled to 1 × 1 × 3 mm, and cropped in-plane around the tumour with a 35 mm margin while retaining the full slice extent. Clip nonzero foreground intensities to the 0.5th–99.5th percentiles and scale to [0, 1]. `affine` is the corresponding 4 × 4 voxel-to-world matrix. Label encodings are defined in `rcfm/labels.py`; missing labels are omitted or set to `null`. Paths are resolved from the working directory.

The two-stage recipe first trains the base aggregator, then initializes regional query pooling from its epoch-6 checkpoint while retaining shared weights, optimizer moments, teacher states, and the original learning-rate schedule:

```bash
python -m rcfm.training --config configs/train.json --stage base --stop-after-epoch 6 --output outputs/base
python -m rcfm.training --config configs/train.json --init-checkpoint outputs/base/epoch006.pt --output outputs/query
```

Training uses one process and one GPU, with full-slice gradient caching, a batch size of 32, a maximum of 20 total epochs, and validation-based early stopping. The base stage must reach epoch 6 before query continuation. Checkpoints include `last.pt`, `best.pt`, and epoch snapshots. Resume with:

```bash
python -m rcfm.training --config configs/train.json --resume outputs/query/last.pt --output outputs/query
```

## Load a model

`load_model` accepts a RectalFM training checkpoint, strictly loads the image encoder, and returns a frozen model in evaluation mode. Loading requires no separate backbone weights or text model. Only load checkpoints from trusted sources.

```python
import torch
from rcfm import load_model
from rcfm.data import Exams

model = load_model("weights/rectalfm.pt", device="cpu")
exams = Exams("data/prepared.jsonl", "pretrain_val", size=224,
              geometry=True, spatial_coverage=True)
with torch.inference_mode():
    embeddings = model.encode_exams([exams[0]["images"]])[0]
```

`embeddings` has shape `(1, 768)`. For GPU inference, move the model and every examination tensor to the same device.

This repository contains source code and configuration only. Model weights, datasets, patient records, and experimental outputs are not included.
