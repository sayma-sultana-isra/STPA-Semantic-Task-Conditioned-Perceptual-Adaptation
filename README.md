# STPA: Semantic Task-Conditioned Perceptual Adaptation

**Intent-Guided Feature Modulation for Dynamic Image Processing**

Course project for **Digital Image Processing (DIP)**.
Paper: *Semantic Task-Conditioned Perceptual Adaptation (STPA): Intent-Guided Feature Modulation for Dynamic Image Processing*

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-FFD21E)
![Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/status-proof--of--concept-blue)

---

## Table of Contents

1. [Overview](#overview)
2. [Key Ideas](#key-ideas)
3. [Architecture](#architecture)
4. [The COCO-STPA Benchmark](#the-coco-stpa-benchmark)
5. [Results](#results)
6. [Repository Structure](#repository-structure)
7. [Getting Started](#getting-started)
8. [Inference Example](#inference-example)
9. [Development History](#development-history)
10. [Limitations](#limitations)
11. [Future Work](#future-work)
12. [Acknowledgements](#acknowledgements)
13. [License](#license)

---

## Overview

Most vision models produce one fixed representation of an image no matter what the user wants. Humans don't work like that: someone looking for cutlery attends to different cues than someone counting plates, even when the image is identical.

Vision-language models such as CLIP usually use **late fusion**: the image is encoded once, and language only influences the final prediction. **STPA** instead lets a natural-language **intent** (e.g. *"Focus on knife"*) change the **visual features themselves** before classification, using a lightweight HyperNetwork that produces feature-wise affine modulation parameters.

We also propose **Multi-Intent Context Divergence (MICD)**, a regularizer that prevents *intent collapse*, the failure case where different intents produce nearly identical visual features.

> This is a **proof-of-concept** study on a small, purpose-built benchmark. All claims are scoped to what the experiments support (see [Limitations](#limitations)).

## Key Ideas

- **Feature-level conditioning**: the intent modifies the visual representation, not just the output.
- **HyperNetwork modulation**: a frozen CLIP text embedding `z` is mapped to `(γ, β)`, which rescale and shift the ViT features.
- **MICD loss**: aligns the similarity geometry of modulated image features with the similarity geometry of intent embeddings, discouraging intent collapse.
- **COCO-STPA**: an intent-conditioned benchmark auto-generated from 500 COCO images.
- **Counterfactual intent probe**: checks whether confidence degrades when the requested object is not in the image.

## Architecture

```
          Image X ──► ViT-B/16 (frozen) ──► V ∈ R^768 ─────────────┐
                                                                    ▼
 Intent I ──► CLIP text encoder (frozen) ──► z ∈ R^512 ──► HyperNetwork H ──► (γ, β)
 "Focus on knife"                                                   │
                                                                    ▼
                                            V' = V ⊙ (1 + γ) + β   (feature modulation)
                                                                    │
                                                                    ▼
                                                  Linear classifier ──► ŷ (77 classes)
```

| Component | Configuration |
|---|---|
| Vision encoder | `google/vit-base-patch16-224` (frozen, CLS token, 768-d) |
| Text encoder | `openai/clip-vit-base-patch32` text tower (frozen, mean-pooled hidden states, 512-d) |
| HyperNetwork | Two MLP heads (`γ` and `β`), each `Linear(512,512) → ReLU → Linear(512,768)` |
| Classifier | `Linear(768, 77)` |
| Category labels | `facebook/detr-resnet-50` `id2label` (used only as a label dictionary) |
| Optimizer | Adam, lr = `1e-4` |
| Epochs / batch size | 5 / 8 |
| Trainable parts | HyperNetwork + classifier only |

### Modulation (Eq. 5)

```
V' = V ⊙ (1 + γ) + β          where (γ, β) = H(z)
```

### MICD loss (Eq. 7) and total objective (Eq. 8)

For two intents `I₁, I₂` on the same image, with embeddings `z₁, z₂` and modulated features `V'₁, V'₂`:

```
L_MICD  = ( CosSim(V'₁, V'₂) − CosSim(z₁, z₂) )²
L_total = L_task + λ · L_MICD
```

- **STPA-v2**: trained with cross-entropy only (no MICD).
- **STPA-v3**: trained with cross-entropy + MICD.

Both share exactly the same backbone, text encoder, HyperNetwork, and classifier; the only difference is the MICD term.

## The COCO-STPA Benchmark

Built automatically from the first 500 images of [`detection-datasets/coco`](https://huggingface.co/datasets/detection-datasets/coco) (train split):

1. COCO numeric category IDs are converted to names with DETR's `id2label`.
2. For every distinct object in an image, an intent `"Focus on <object>"` is generated with that object as the target label.

So one image with a plate, a knife and a spoon yields three samples, each with a different intent and a different answer.

| Quantity | Value |
|---|---|
| Source COCO images | 500 |
| Total intent-answer samples | 1,194 |
| Training samples (80%) | 955 |
| Test samples (20%) | 239 |
| Object classes | 77 |
| Intent template | `"Focus on <object>"` |
| Split | `random_split`, seed = 42 |
| MICD intent pairs | 765 pairs (images with ≥ 2 objects; up to 3 pairs per image); 612 train / 153 held out |

## Results

### Quantitative (held-out test split, 239 samples)

| Model | Accuracy (%) | Precision | Recall | Macro F1 |
|---|---:|---:|---:|---:|
| STPA-v2 (CE only) | 76.57 | 0.6447 | 0.6524 | 0.6289 |
| **STPA-v3 (CE + MICD)** | **84.94** | **0.7353** | **0.7561** | **0.7314** |

STPA-v3 improves over STPA-v2 by **+8.37 pp accuracy** and **+10.25 pp macro F1** in this controlled, within-framework comparison.

> This compares two variants of our own architecture. It is **not** a comparison against externally trained late-fusion baselines (see [Limitations](#limitations)).

### Training loss (STPA-v3)

| Epoch | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Loss | 3.8297 | 2.2145 | 1.0391 | 0.4573 | 0.2210 |

The loss decreases monotonically. Figures (`assets/`):

| Training loss | Top-10 confusion matrix |
|---|---|
| ![loss](assets/stpa_v3_loss_curve.png) | ![cm](assets/top10_confusion_matrix.png) |

### Counterfactual intent case study (single image, STPA-v3)

| Intent | Prediction | Confidence |
|---|---|---:|
| Focus on cake *(present)* | cake | 0.938 |
| Focus on knife | cake | 0.480 |
| Focus on spoon | cake | 0.387 |
| Focus on airplane | cake | 0.395 |
| Focus on elephant | cake | 0.378 |
| Focus on dinosaur | door | 0.323 |

Confidence is highest when the intent matches an object in the image and drops for irrelevant intents, which is consistent with intent-aware (rather than intent-blind) processing. This is an **n = 1 illustration**, not a systematic evaluation.

### Notebook guide
**`model run.ipynb`**
| Stage | What it does |
|---|---|
| Setup | Install `transformers datasets accelerate timm pillow`, select CUDA/CPU |
| Data | Load `detection-datasets/coco` (`train[:500]`), map IDs → names with DETR `id2label`, build `(image, "Focus on <obj>", obj)` samples → 1,194 samples, 77 classes |
| Models | Load frozen CLIP text encoder and frozen ViT-B/16 |
| STPA-v1 | Baseline: HyperNetwork produces **γ only** (`V' = V ⊙ (1+γ)`) on the CLS feature |
| STPA-v2 | HyperNetwork produces **γ and β** (`V' = V ⊙ (1+γ) + β`); proper 80/20 split; cross-entropy only |
| STPA-v3 | Builds intent pairs, trains with cross-entropy + MICD |
| Evaluation | Accuracy, macro precision/recall/F1, confusion matrix (top-10 classes), counterfactual intent test, loss curve |
| Export | Saves checkpoints (`stpa_v1/v2/v3.pth`) and metrics (`.json`) to Google Drive |

**`dataset.ipynb`: GQA exploration**

The original plan was to build STPA on [GQA](https://cs.stanford.edu/people/dorarad/gqa/). This notebook:

1. Downloads the GQA questions (`questions1.2.zip`, ~1.4 GB).
2. Reservoir-samples 5,000 questions from `train_balanced_questions.json`.
3. Matches image IDs against Visual Genome `image_data.json` (4,758 images) and downloads them.
4. Saves the subset as JSON/CSV and the images to Google Drive.

GQA proved too heavy for free-tier Colab iteration, so the final work moved to the lighter **COCO-STPA** benchmark. This notebook is kept for reproducibility of that exploration.

## Getting Started

Everything was developed and run on **Google Colab (GPU)**.

### Run on Colab (recommended)

1. Open `model run.ipynb` in Colab (*Runtime → Change runtime type → GPU*).
2. Run the cells top to bottom. The first cell installs dependencies and the COCO subset is streamed from the Hugging Face Hub (the first load downloads large shards, so it takes a while).
3. The notebook mounts Google Drive and saves checkpoints/results to `/content/drive/MyDrive/DIP/`. Create that folder first, or change the save paths.

Optionally add a Hugging Face token (`HF_TOKEN` in Colab secrets) for faster downloads.

### Run locally

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv .venv && source .venv/bin/activate
pip install torch transformers datasets accelerate timm pillow scikit-learn matplotlib jupyter

jupyter notebook model run.ipynb
```

Remove or replace the Colab-only cells (`google.colab` Drive mounting) and the `/content/drive/...` paths when running locally. A CUDA GPU is strongly recommended.

### Suggested `requirements.txt`

```
torch
transformers
datasets
accelerate
timm
pillow
scikit-learn
matplotlib
ijson      # only for dataset.ipynb
pandas     # only for dataset.ipynb
```

## Inference Example

Using a saved STPA-v3 checkpoint (class definitions as in the notebook):

```python
import torch, torch.nn as nn
from transformers import CLIPTokenizer, CLIPTextModel, ViTImageProcessor, ViTModel

device = "cuda" if torch.cuda.is_available() else "cpu"

class STPAHyper(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 768))
        self.beta  = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 768))
    def forward(self, z):
        return self.gamma(z), self.beta(z)

ckpt = torch.load("stpa_v3.pth", map_location=device)
answer_vocab = ckpt["answer_vocab"]

hyper = STPAHyper().to(device);  hyper.load_state_dict(ckpt["hyper_v3"]);  hyper.eval()
clf = nn.Linear(768, len(answer_vocab)).to(device)
clf.load_state_dict(ckpt["classifier_v3"]);  clf.eval()

tok  = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
text = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
proc = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
vit  = ViTModel.from_pretrained("google/vit-base-patch16-224").to(device).eval()

@torch.no_grad()
def predict(image, intent):
    t = tok([intent], return_tensors="pt", padding=True, truncation=True).to(device)
    z = text(**t).last_hidden_state.mean(dim=1)                 # intent embedding
    v = vit(**proc(images=[image.convert("RGB")], return_tensors="pt").to(device)).last_hidden_state[:, 0, :]
    gamma, beta = hyper(z)
    probs = torch.softmax(clf(v * (1 + gamma) + beta), dim=1)
    conf, idx = probs.max(dim=1)
    return answer_vocab[idx.item()], conf.item()

# from PIL import Image
# print(predict(Image.open("kitchen.jpg"), "Focus on knife"))
```

A low confidence for an intent that does not match the image content is the signal explored in the counterfactual study.

## Development History

The notebook records the iterations that led to the final model:

| Version | Modulation | Loss | Evaluation set | Accuracy |
|---|---|---|---|---:|
| STPA-v1 | `γ` only | CE | full dataset (incl. training samples) | 78.73% |
| STPA-v2 (first run) | `γ` and `β` | CE | full dataset (incl. training samples) | 99.92% |
| **STPA-v2** (final) | `γ` and `β` | CE | **held-out 20% test split** | **76.57%** |
| **STPA-v3** (final) | `γ` and `β` | CE + MICD | **held-out 20% test split** | **84.94%** |

The v1 and first v2 numbers were measured on data the model had trained on and are shown only for transparency. Only the held-out numbers are used in the paper.

## Limitations

We are explicit about scope:

- **No late-fusion baseline.** The v2 → v3 gain is an *internal ablation*; we did not train or evaluate CLIP zero-shot or concatenation-based fusion on COCO-STPA.
- **Small dataset.** 500 images, 1,194 samples, 77 classes, with a simple single-object template (`"Focus on <object>"`). About 3 test samples per class, so per-class metrics are noisy.
- **Single run.** All numbers come from one training run per configuration, with no seed variance reported.
- **Counterfactual analysis is anecdotal.** One image only; a systematic evaluation is needed.
- **Shallow modulation.** `(γ, β)` is applied once to the pooled ViT output, not inside the attention layers.
- **No intent-collapse metric.** The claim that MICD reduces intent collapse is an interpretation and was not measured directly (e.g. via variance of `(γ, β)` across intents).

## Future Work

1. Add an explicit late-fusion baseline (CLIP zero-shot / concatenation) on COCO-STPA.
2. Repeat training over multiple seeds and report mean ± std.
3. Build a larger, quantitative counterfactual evaluation set with aggregate calibration statistics.
4. Move modulation inside the transformer's attention (Q/K/V) blocks.
5. Evaluate on GQA and Visual Genome, add localization/attention visualization, and build an unknown-intent / OOD detector from the confidence behavior.

## Acknowledgements

- [Vision Transformer](https://arxiv.org/abs/2010.11929) (`google/vit-base-patch16-224`)
- [CLIP](https://arxiv.org/abs/2103.00020) (`openai/clip-vit-base-patch32`)
- [DETR](https://arxiv.org/abs/2005.12872) (`facebook/detr-resnet-50`) for COCO label names
- [HyperNetworks](https://arxiv.org/abs/1609.09106), [FiLM](https://arxiv.org/abs/1709.07871), and [Conditional Batch Norm](https://arxiv.org/abs/1707.00683) as conceptual foundations
- [MS COCO](https://cocodataset.org), [GQA](https://cs.stanford.edu/people/dorarad/gqa/), and [Visual Genome](https://visualgenome.org)
- Hugging Face Transformers and Datasets, and Google Colab for compute

## License

Specify a license for your repository (e.g. MIT) and add a `LICENSE` file. Note that the underlying datasets and pretrained models have their own licenses.
