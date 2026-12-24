# Organ first? Flat vs. hierarchical multi-cancer image classification

CE6146 Introduction to Deep Learning, final project (National Central University, Fall 2026), Group 8.

**Question.** Doctors usually decide *which organ* first and *which subtype* second. Does a deep model
also benefit from that order? We compare a single flat 26-class classifier against an organ-first
two-stage model (an organ router followed by 8 per-organ experts) on a near-duplicate-aware split.

**Answer.** No. Organ routing is almost perfect (3 to 6 routing errors out of 13,456 test images), and
almost all remaining errors are between subtypes of the same organ, so the hierarchy adds parameters
and latency without improving accuracy.

## Dataset

[Multi Cancer Dataset](https://www.kaggle.com/datasets/obulisainaren/multi-cancer) on Kaggle
(`obulisainaren/multi-cancer`): 130,002 images, 8 cancer types (organs), 26 subtypes, about 5,000
images per subtype, from several imaging modalities (H&E histopathology, blood smear, Pap smear, MRI, CT).

The images are **not** included in this repository. Download them from Kaggle, for example:

```bash
pip install kaggle            # needs an API token in ~/.kaggle/kaggle.json
kaggle datasets download -d obulisainaren/multi-cancer -p data --unzip
```

The code walks the folder recursively and reads labels from the folder names
(`<organ>/<subtype>/<image>.jpg`), so the exact top-level folder does not matter.

## Method

- **Near-duplicate-aware group split.** The dataset was balanced by augmenting small source sets, so many images
  have rotated or flipped near-duplicates. We hash every image with a rotation/flip-invariant pHash
  (`src/leakage.py`), group near-duplicates (Hamming distance ≤ 6, same subtype) and keep each group on
  one side of the split. Per subtype: 1,500 train / 250 val / 500 test before grouping, giving
  train 39,000 / val 6,611 / test 13,456 images.
- **Backbones.** ResNet-18 and Swin-T (`swin_tiny_patch4_window7_224`), ImageNet pre-trained (timm).
- **Variants compared** (`run_twostage.py`):
  | Variant | Description |
  |---|---|
  | flat 26-way | one classifier over all 26 subtypes |
  | multi-task heads | shared backbone with a subtype head and an organ head |
  | flat + organ mask | flat model, masked to the subtypes of the router's predicted organ |
  | two-stage (hard) | organ router, then the expert of the predicted organ |
  | two-stage (soft) | sum over organs of P(organ) × P(subtype given organ) |
  | oracle organ + experts | experts given the true organ (upper bound for routing) |
- **Training.** 224×224, AdamW, cosine schedule with warm-up, label smoothing 0.1, mixed precision,
  flips, 90° rotations, colour jitter, random-resized crop; 6 epochs; model selection by validation macro-F1.
- **Metrics.** Top-1 accuracy, macro-F1, organ accuracy, hierarchical consistency, cross-organ vs.
  within-organ errors, and error propagation from the router.

## Results (group-split test set, 13,456 images)

| Model | Accuracy | Macro-F1 | Errors | Routing errors | Params (M) | ms / img |
|---|---|---|---|---|---|---|
| ResNet-18 flat 26-way | 98.69 | 98.67 | 176 | | 11.2 | 0.43 |
| ResNet-18 multi-task heads | 98.69 | 98.65 | 176 | | 11.2 | 0.49 |
| ResNet-18 two-stage (hard) | 98.70 | 98.68 | 175 | 6 | 100.6 | 0.73 |
| ResNet-18 oracle organ + experts | 98.74 | 98.73 | 169 | 0 | 89.4 | 0.40 |
| Swin-T flat 26-way | 99.64 | 99.63 | 49 | | 27.5 | 5.12 |
| **Swin-T multi-task heads** | **99.69** | **99.68** | **42** | | 27.5 | 5.12 |
| Swin-T two-stage (hard) | 99.57 | 99.58 | 58 | 3 | 247.7 | 10.01 |
| Swin-T oracle organ + experts | 99.59 | 99.60 | 55 | 0 | 220.2 | 4.97 |

Full tables, per-class recall, per-organ recall and confusion matrices are in [`results/`](results/).
Oral cancer is the hardest organ for every variant (about 92% recall with ResNet-18, 97% with Swin-T).
Latency was measured on different GPUs (ResNet-18 on an RTX 4070 SUPER, Swin-T on a Kaggle GPU), so compare it only within a backbone.

## ResNet-18 fine-tuning ablation (slides 4-7)

[`resnet18_ablation/`](resnet18_ablation/) holds the earlier flat ResNet-18 study, with its own code, data audit,
fixed split and per-image predictions (documentation in Chinese). It uses a **different split and training setup**
from the main experiment, so its numbers are not directly comparable with the table above.

| Experiment | Setup | Test accuracy | Test macro-F1 |
|---|---|---|---|
| A | frozen backbone | 93.45 | 93.36 |
| **B** | **full fine-tuning** | **98.63** | **98.59** |
| C | fine-tuning + affine augmentation | 98.47 | 98.48 |

Split: 77,672 train / 25,576 val / 25,399 test images. `make setup && make replay` inside that folder recomputes
these metrics from the stored predictions, without the dataset or a GPU.

## Reproducibility

- **Fixed seed.** `seed_everything(42)` seeds Python, NumPy and PyTorch, and the split uses
  `numpy.random.default_rng(42)`. Re-running `run_twostage.py` on the same dataset rebuilds the same split.
- **Exact split files.** [`splits/`](splits/) holds the train / val / test lists used for every result here
  (39,000 / 6,611 / 13,456 images). Paths are relative to the dataset root (`<organ>/<subtype>/<file>`).
  The ResNet-18 run (local) and the Swin-T run (Kaggle) produced identical splits.
- **Environment.** `requirements.txt` pins the torch and timm versions of the Kaggle run
  (Python 3.13, torch 2.11.0, timm 1.0.32, Tesla T4).
- **Hyper-parameters.** 6 epochs, batch size 64, AdamW; learning rate 3e-4 for ResNet-18 and 1e-4 for Swin-T.
  All defaults are the `argparse` options at the top of `main()` in `run_twostage.py`.

## How to run

```bash
pip install -r requirements.txt
python run_twostage.py --root "data/Multi Cancer" --archs resnet18 --out outputs_twostage
python run_twostage.py --root "data/Multi Cancer" --archs swin_tiny_patch4_window7_224 --out outputs_swin --workers 4
```

Outputs go to `<out>/results` (CSV / JSON), `<out>/figures` (PNG) and `<out>/checkpoints` (ignored by git).
The first run hashes all images for the group split (cached in `<out>/hashes.npz`).
ResNet-18 takes about 45 minutes on an RTX 4070 SUPER; Swin-T about 2.5 hours on a Kaggle GPU.

**On Kaggle.** `python kaggle/make_notebook.py` rebuilds `kaggle/twostage_kaggle.ipynb` from the sources.
Either open it in a Kaggle notebook with the dataset attached (GPU + Internet on), or copy
`kaggle/kernel-metadata.template.json` to `kaggle/kernel-metadata.json`, set your username, and run
`kaggle kernels push -p kaggle`.

## Repository layout

```
run_twostage.py     main experiment: group split, all variants, metrics, figures
src/data.py         dataset index, per-class and group-aware splits, transforms, loaders
src/leakage.py      rotation/flip-invariant pHash and near-duplicate groups
src/models.py       timm backbones with flat or subtype+organ heads
src/train.py        AMP training loop and evaluation metrics
src/explain.py      confusion matrix and other plots
kaggle/             notebook builder and Kaggle kernel template
splits/             exact train / val / test image lists (relative paths)
results/            final metrics and figures for ResNet-18 and Swin-T
resnet18_ablation/  separate ResNet-18 A/B/C study (slides 4-7) with its own split and reports
```

## Limitations

Research use only, not a diagnostic tool. pHash finds rotated and flipped copies but misses crops and
zooms, so leakage between splits is reduced but not ruled out: many images are augmented copies of a much
smaller set of originals (for example, 250 originals per lung and colon class), and the dataset has no
original-image or patient IDs to group by. Each organ comes from a different source dataset and modality, which
makes organ identification close to trivial and may explain why organ-first routing does not help.
