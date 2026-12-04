# Fake Dating Profile Image Detector

Three-class image classifier to detect **real**, **photoshopped**, and **AI-generated** face images, targeting dating app trust and safety.

Beyond classification, the project uses **Grad-CAM** to ask three questions about the detectors:

1. **Where do they look?** Which face regions drive each class, each kind of photoshop edit, and the AI faces they catch or miss on never-seen data.
2. **Are those explanations faithful?** Does removing what Grad-CAM highlights actually change the prediction?
3. **Do the explanations survive realistic degradations** such as JPEG compression and downscaling?

For a summary of what was done, what every file does and all results (written for the report), see [HANDOVER.md](HANDOVER.md).

## What this folder already contains

This folder ships with everything the pipeline produces, so any step can be rerun on its own:

| Path | Produced by | Lets you skip |
|---|---|---|
| `data/raw/` | Step 3 (downloads, about 10 GB) | Steps 2–3 |
| `data/processed/` (also zipped as `data/processed.zip`) | Step 4 | Step 4 |
| `data/cross_eval/` | Step 5 | Step 5 |
| `checkpoints/*.pth`, `checkpoints/*.joblib` | Steps 6–7 (about 5.5 h of training) | Steps 6–7 |
| `data/features/` | Step 7 | `extract_features.py` |
| `data/gradcam/` | Step 11, `compute` and `regions` | the GPU part of Step 11 |
| `results/` | Steps 6–11 | nothing; rerunning overwrites these |

You still need Step 1 (the environment). Rerunning Step 4 rebuilds the identical split from `data/raw/`. Rerunning Step 5 does nothing while `data/cross_eval/` already has images (`--force` downloads it again).

`data/` and `checkpoints/` are not tracked by git (too large for GitHub); share them together with the repository.

## Project Structure

```
ecs174-proj/
├── README.md                # This file: how to reproduce everything
├── HANDOVER.md              # Summary of the work, file guide and results, for the report
├── environment.yml          # Conda environment (pinned versions)
├── config.py                # Central configuration (paths, hyperparameters, classes)
├── prepare_data_local.py    # Organise raw data into person-aware train/val/test splits
├── prepare_data_cross.py    # Build cross-dataset evaluation set from Kaggle sources
├── prepare_data.py          # Older single-source preparation script (not used below)
├── dataset.py               # PyTorch Dataset, transforms, DataLoader factory
├── models/
│   ├── efficientnet.py      # EfficientNet-B0 backbone (5.3M params, 1280-d features)
│   ├── resnet.py            # ResNet-50 backbone (25M params, 2048-d features)
│   ├── deit.py              # DeiT-Small transformer (22M params, 384-d features)
│   ├── vit.py               # ViT-Base transformer (86M params, 768-d features)
│   └── ensemble.py          # Random Forest + XGBoost pipelines on backbone features
├── train_cnn.py             # Two-phase CNN training (frozen head → full fine-tune)
├── train_transformer.py     # Two-phase transformer training (DeiT / ViT)
├── extract_features.py      # Extract penultimate-layer features for ensemble models
├── train_ensemble.py        # Train RF + XGBoost on extracted features
├── evaluate.py              # Cross-model comparison, confusion matrices, quick Grad-CAM figure
├── evaluate_robustness.py   # Robustness evaluation under realistic image degradations
├── evaluate_cross_dataset.py# Binary real-vs-fake evaluation on never-seen Kaggle data
├── explain.py               # Grad-CAM experiments (7 steps, see "Grad-CAM experiments")
├── gradcam_core.py          # Grad-CAM for CNNs and ViTs, image lists, map helpers
├── face_regions.py          # Face-region masks (YuNet landmarks) and edit-difference maps
└── utils.py                 # Seeding, metrics, plotting, result persistence
```

---

## Reproducing everything from scratch

Follow the steps in order. Every command is run from the repository root with the conda environment active. The commands work in Windows PowerShell, Linux and macOS shells unless a note says otherwise.

### What you need

- **Conda** (Miniconda or Anaconda).
- **An NVIDIA GPU** with a recent driver. The published results were produced on an RTX 4060 Laptop GPU (8 GB). A CPU works for everything, but training then takes days instead of hours.
- **About 30 GB of free disk space** (raw datasets about 10 GB, processed copies about 3 GB, cross-dataset set about 4 GB, plus download caches, features and checkpoints).
- **A free Kaggle account** for four of the five datasets.

### Step 1: Create the environment

```bash
conda env create -f environment.yml
conda activate fake-profile-detector
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print `2.6.0+cu124 True`. If it prints `False`, PyTorch cannot see your GPU: update the NVIDIA driver, or accept CPU-only speed.

**No NVIDIA GPU?** Before creating the environment, change the line `--extra-index-url https://download.pytorch.org/whl/cu124` in `environment.yml` to `--extra-index-url https://download.pytorch.org/whl/cpu`.

### Step 2: Set up Kaggle access

1. Sign in at kaggle.com, open **Settings → API → Create New Token**. This downloads `kaggle.json`.
2. Move it to:
   - Windows: `C:\Users\<you>\.kaggle\kaggle.json`
   - Linux / macOS: `~/.kaggle/kaggle.json`, then run `chmod 600 ~/.kaggle/kaggle.json`
3. Check it works: `kaggle datasets list -s faces` should print a table, not an error.

If a download below fails with `403 Forbidden`, open that dataset's Kaggle page in a browser while signed in and accept its terms, then retry.

### Step 3: Download the raw datasets

Two datasets are required and a third (C) is optional; they go under `data/raw/`. Run these commands from the repository root.

> **Windows PowerShell:** type `curl.exe`, not `curl` (in PowerShell 5.1, `curl` is a different command).

```bash
# A. 140k Real and Fake Faces → "real" and "AI-generated" classes (about 4 GB)
kaggle datasets download -d xhlulu/140k-real-and-fake-faces -p data/raw/ai_generated --unzip

# B. CelebHQ-FM face manipulations → "photoshopped" class (2 × 1.4 GB)
curl -L --create-dirs -o data/raw/photoshopped/train.zip https://38cc41b1-f06c-4fbf-a324-696bb06cd45e.s3.amazonaws.com/face-manipulations-datasets/celebhq-fm/train.zip
curl -L --create-dirs -o data/raw/photoshopped/test.zip https://38cc41b1-f06c-4fbf-a324-696bb06cd45e.s3.amazonaws.com/face-manipulations-datasets/celebhq-fm/test.zip
tar -xf data/raw/photoshopped/train.zip -C data/raw/photoshopped
tar -xf data/raw/photoshopped/test.zip -C data/raw/photoshopped

# C. Photoshopped Faces → optional: none of its images end up in the splits (see Step 4)
kaggle datasets download -d tbourton/photoshopped-faces -p data/raw/photoshopped --unzip
```

You can delete `train.zip` and `test.zip` after extracting. `tar` ships with Windows 10 and later.

Check that the result looks exactly like this:

```
data/raw/
├── ai_generated/
│   ├── real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}/   # 70,000 real + 70,000 fake in total
│   └── train.csv, valid.csv, test.csv                              # not used
└── photoshopped/
    ├── train/<person_id>/     # 1,141 person folders (dataset B)
    ├── test/<person_id>/      #   588 person folders (dataset B)
    ├── modified/              # 1,000 images (dataset C, read but never selected)
    ├── original/              # dataset C, not used
    └── reference/             # dataset C, not used
```

Dataset C is optional (see Step 4); without it, these three folders are simply missing. If dataset C unpacked into an extra folder (for example `data/raw/photoshopped/photoshopped-faces/modified/`), move `modified/`, `original/` and `reference/` up one level.

Each dataset B person folder holds the original photo, an unedited re-render and the edits:

```
data/raw/photoshopped/test/1/
├── 1_orig.jpg         # original photo → used as extra "real" images
├── 1_none.jpg         # same face re-rendered with no edit (used by the Grad-CAM edit analysis)
├── 1_ref.jpg          # reference photo of the same person (ignored)
└── 1_<edit>.jpg       # edits: smile_high, old_low, angry, purple_hair, Taylor_Swift, …
```

`real/` images of dataset A are FFHQ photos (real class). `fake/` images are StyleGAN faces (AI-generated class).

### Step 4: Build the train / val / test splits

```bash
python prepare_data_local.py
```

This performs **person-aware splitting** to prevent identity leakage:
- Dataset B's own `train/` and `test/` persons are pooled, then split 70/15/15 into train/val/test groups, so no person appears in two splits. Because of the pooling, all 12 edit types appear in every split, including the 7 that dataset B gives only to its own test persons.
- Every person contributes **all** their edits to their split's photoshopped pool, and their `_orig.jpg` to the real pool.
- Per-split caps are computed so final image counts land on 70/15/15.
- All three classes are balanced within each split (1:1:1). Real images are topped up from dataset A; AI-generated images come from dataset A.
- Dataset C (`modified/`) is appended to the training pool after the dataset B edits. The validation split runs out of edits first (1,876), which caps training at 8,754, and dataset B alone already supplies 8,892 training edits. So none of dataset C's images are selected, and the splits are identical with or without it.

Output: `data/processed/{train,val,test}/{real,photoshopped,ai_generated}/`. Expected counts:

| Split | Per class | Total |
|---|---|---|
| train | 8,754 | 26,262 |
| val | 1,876 | 5,628 |
| test | 1,876 | 5,628 |

The split is seeded (`--seed 42` by default), so it is the same on every machine.

### Step 5: Build the cross-dataset evaluation set

```bash
python prepare_data_cross.py
```

This downloads two more Kaggle datasets with `kagglehub` (it uses the same `kaggle.json`) and writes a balanced, binary real-vs-AI set that shares no source with training:

| Class | Source | Notes |
|---|---|---|
| AI-generated | Kaggle `shavaizbutt/ai-face-dataset-3000-images` | ~3,000 AI faces, different generator from the StyleGAN training pool |
| Real | Kaggle `badasstechie/celebahq-resized-256x256` | CelebA-HQ portraits, sampled to match the AI count |

Output: `data/cross_eval/{real,ai_generated}/`, 2,997 images each. Options: `--src_ai` / `--src_real` to use manually extracted folders instead of `kagglehub`, `--n_real N` to change the real count, `--force` to redownload.

### Step 6: Train the four backbones

```bash
python train_cnn.py --model efficientnet          # about 45 min on an RTX 4060 Laptop GPU
python train_cnn.py --model resnet                # about 1 h
python train_transformer.py --model deit          # about 1 h
python train_transformer.py --model vit           # about 2.5–3 h
```

Two-phase training strategy:
1. **Phase 1** (epochs 1–5): backbone frozen, only the classification head trains, with a high learning rate.
2. **Phase 2** (epochs 6–20): full fine-tuning with a lower learning rate and cosine annealing.

The checkpoint with the best validation accuracy is kept and evaluated on the test set.

Outputs per model:
- Checkpoint: `checkpoints/<model>_best.pth`
- Training curves: `results/<model>/training_curves.png`
- Test metrics: `results/<model>/summary.json`, `classification_report.txt`, `confusion_matrix.png`

If you run out of GPU memory, add `--batch_size 16`. GPU training is not bit-for-bit deterministic, so a retrained model scores close to, but not exactly, the numbers in `results/`.

### Step 7: Extract features and train the ensembles

```bash
python extract_features.py --backbone efficientnet
python extract_features.py --backbone resnet
python extract_features.py --backbone deit
python extract_features.py --backbone vit

python train_ensemble.py --backbone efficientnet
python train_ensemble.py --backbone resnet
python train_ensemble.py --backbone deit
python train_ensemble.py --backbone vit
```

`extract_features.py` passes all splits through the frozen backbone (no augmentation) and saves the penultimate-layer features to `data/features/<backbone>/{train,val,test}_{features,labels}.npy`.

`train_ensemble.py` trains Random Forest and XGBoost on those features. Train and val are merged: the backbone is frozen, so there is no leakage risk.

Outputs:
- Models: `checkpoints/{random_forest,xgboost}_<backbone>.joblib`
- Test metrics: `results/{random_forest,xgboost}_<backbone>/`

### Step 8: Evaluate and compare all models

```bash
python evaluate.py
```

This evaluates all four backbones and their ensembles on the test set (`--backbone <name>` for one), and also times inference.

Generates, in `results/comparison/`:
- Confusion matrices for all trained models
- `model_comparison.png`: accuracy and macro-F1 bar chart
- `accuracy_vs_time.png`: accuracy against inference throughput
- With `--gradcam`: a quick six-image Grad-CAM figure for the CNNs. The full Grad-CAM analysis is Step 11.

### Step 9: Robustness under image degradations

```bash
python evaluate_robustness.py --backbone efficientnet
python evaluate_robustness.py --backbone resnet
python evaluate_robustness.py --backbone deit
python evaluate_robustness.py --backbone vit
```

Dating-app photos typically go through JPEG recompression, resizing, and screenshotting. This script applies realistic degradations to the test set and re-evaluates each backbone and its ensembles:

| Condition | Description |
|---|---|
| `clean` | No degradation (baseline) |
| `jpeg_q50` | JPEG compression at quality 50 |
| `jpeg_q20` | JPEG compression at quality 20 |
| `resize_0.5x` | Downscale to 50% then upscale back |
| `resize_0.25x` | Downscale to 25% then upscale back |
| `combined` | JPEG q50 + resize 0.5x (typical dating app pipeline) |

Output: `results/robustness/` (confusion matrices per condition, `robustness_<backbone>.png`, summary tables printed).

### Step 10: Cross-dataset evaluation

```bash
python evaluate_cross_dataset.py --backbone efficientnet
python evaluate_cross_dataset.py --backbone resnet
python evaluate_cross_dataset.py --backbone deit
python evaluate_cross_dataset.py --backbone vit
```

The trained models output 3 classes but the cross-eval set is binary, so predictions are collapsed at metric time: any non-`real` prediction counts as `fake`, and `P(fake)` for AUC is `1 − P(real)`.

| Metric | Description |
|---|---|
| Binary accuracy / macro-F1 / AUC | Standard real-vs-fake performance |
| TPR (fake) | Recall on AI side: fraction of unseen AI faces correctly flagged |
| TNR (real) | Specificity: fraction of CelebA-HQ images correctly kept as real |
| Per-class prediction breakdown | For wrong AI predictions, which 3-class label was assigned |

Output: `results/cross_eval/` (`cm_<model>.png`, `metrics_<backbone>.png`, `summary_<backbone>.json`).

### Step 11: Grad-CAM experiments

```bash
python explain.py all
```

This runs all seven steps below (about 50 minutes on an RTX 4060 Laptop GPU). It needs the four checkpoints from Step 6, `data/processed/test/` from Step 4 and `data/cross_eval/` from Step 5. The face detector (YuNet, about 230 KB) downloads to `checkpoints/` on first use.

To try the pipeline quickly on a small sample first, without touching the real outputs:

```bash
python explain.py all --per_class 30 --out results/gradcam_trial --cache data/gradcam_trial
```

You can also run the steps one at a time, in this order. Steps 1 and 2 save arrays to `data/gradcam/`; the later steps read them.

```bash
python explain.py compute      # 1. Grad-CAM maps for every test + cross-dataset image, 4 models   (GPU)
python explain.py regions      # 2. face regions per image + edit-difference maps                  (CPU)
python explain.py analyze      # 3. where the models look: figures + tables                         (CPU)
python explain.py deletion     # 4. faithfulness: deletion curves                                   (GPU)
python explain.py occlusion    # 5. faithfulness: blur one face region at a time                    (GPU)
python explain.py robustness   # 6. do the maps stay stable under JPEG / resize?                    (GPU)
python explain.py sanity       # 7. maps must change when learned weights are destroyed             (GPU)
```

All figures and the CSV tables behind them go to `results/gradcam/`. See the next section for what each experiment does and how to read it.

---

## Grad-CAM experiments

### Method

**Grad-CAM** (Selvaraju et al., 2017) weights a layer's feature maps by the average gradient of the class score and keeps the positive part. It shows which image areas pushed the model towards a class. `gradcam_core.py` implements it for all four backbones:

| Model | Layer explained | Map size |
|---|---|---|
| EfficientNet-B0 | `backbone.bn2` (last convolutional features) | 7 × 7 |
| ResNet-50 | `backbone.layer4` | 7 × 7 |
| DeiT-Small | output of `backbone.blocks[-2]` (tokens entering the last block) | 14 × 14 |
| ViT-Base | output of `backbone.blocks[-2]` | 14 × 14 |

For the transformers, the head reads only the CLS token, so patch tokens leaving the last block get no gradient. The tokens *entering* the last block are used instead. The often-used `blocks[-1].norm1` gives all-zero maps for most images with our ViT-Base.

Maps are computed for the **predicted class** (and the true class is saved too). Every map is then normalised to sum to 1, so it can be read as "share of attention".

**Face regions.** OpenCV's YuNet detector finds the face box, both eyes, the nose tip and both mouth corners. `face_regions.py` turns them into five regions: `outside` (hair, background, neck, clothes), `skin` (rest of the face oval), `eyes` (with eyebrows), `nose` and `mouth`. Images where no face is found are left out of region statistics, and the detection rate is printed. Check `results/gradcam/region_examples_*.png` to see the regions drawn on real images.

**Baselines.** A heatmap result only means something compared to a null:
- *Centre blob*: a Gaussian at the image centre with the same spread as the model's average map. Low-resolution Grad-CAM maps tend to be central blobs, so this tests whether a map says more than "the middle of the picture".
- *Uniform / area*: a share equal to the region's area.
- *Random blobs*: random smooth patterns, used as the control in the deletion and occlusion tests.

### The experiments

| Step | Question | What it does |
|---|---|---|
| `analyze` | Where do the models look? | Mean map per class; share of Grad-CAM energy in each face region against the centre-blob baseline; the same per photoshop edit type; caught vs missed AI faces on the cross-dataset set. |
| `deletion` | Are the maps faithful? | Blurs the top 0–60% of pixels ranked by Grad-CAM and tracks the model's confidence in its original prediction. Compares with blurring central or random pixels (Petsiuk et al., 2018). 200 test images per class by default. |
| `occlusion` | Cross-check without Grad-CAM | Blurs one face region at a time and measures the accuracy drop per class. The control blurs the same number of pixels in random blobs. All test images with a detected face. |
| `robustness` | Do maps survive degradation? | Same six conditions as Step 9. Degraded images are explained for the class predicted on the clean image; reports Pearson r and top-20% overlap (IoU) with the clean map. 150 per class by default. |
| `sanity` | Do maps depend on what was learned? | Re-initialises the head, then the head plus the top layers, and measures the rank correlation with the trained maps (Adebayo et al., 2018). 100 per class by default. |

Blurring (Gaussian, σ = 8 px at 224 px) is used to remove content instead of painting pixels grey. It removes the fine detail a fake detector relies on while keeping colours and layout, so perturbed images stay close to natural photos.

### Outputs (`results/gradcam/`)

| File | What it shows |
|---|---|
| `compute_summary.csv` | Accuracy per model and image set (should match Steps 6 and 10), and the share of empty maps |
| `region_examples_{test,cross_eval}.png` | The five face regions drawn on sample images |
| `examples_test.png` | The same images explained by every model, two per class |
| `examples_cross_eval.png` | Never-seen AI faces that most models missed, next to ones all models caught |
| `mean_maps_test.png` | Average map per class and model (correct predictions) on the class's mean face |
| `mean_maps_cross_eval.png` | Average map for real faces kept, AI faces caught and AI faces missed |
| `region_shares.csv` | Share of Grad-CAM energy per region, per model, class or group, with baselines |
| `region_shares_test.png` | Region shares per class; white dots = centre-blob baseline |
| `region_shares_cross_eval.png` | Region shares for AI caught vs AI missed vs real kept |
| `edit_types.csv` | Per edit type: recall, flagged-as-fake rate, energy in the edited area, region shares |
| `edit_recall.png` | Recall for each photoshop edit type |
| `edit_attention.png` | Share of Grad-CAM energy in the 20% of pixels each edit changed most (dashed line = uniform attention) |
| `deletion.csv`, `deletion_auc.csv`, `deletion.png` | Deletion curves and their area (lower = more faithful) |
| `occlusion.csv`, `occlusion.png` | Accuracy drop per blurred region and class; white dots = same-size random blur |
| `robustness.csv`, `robustness.png` | Map similarity and accuracy per degradation |
| `sanity.csv`, `sanity.png` | Rank correlation between trained and randomised maps |

### How to read the results

- **Region shares.** A region "matters" when its bar is clearly above the centre-blob dot and its area share (`region_shares.csv`). If the bars sit on the dots, the map says little beyond "the middle of the image".
- **Deletion.** If the Grad-CAM curve falls faster than both baselines, the map points at evidence the model really uses. If random blobs hurt as much or more, the evidence is spread across the image, not concentrated where Grad-CAM points.
- **Occlusion.** Compare each bar with its white dot. A region whose drop is well above the same-size random blur is specifically important for that class.
- **Cross-dataset groups.** If missed AI faces show a different region pattern from caught ones (for example more `outside`), the model's shortcut is visible.
- **Robustness.** A low map similarity together with a large accuracy drop means the degradation destroyed the cue the model was using.
- **Sanity.** Correlations near 0 after randomisation are good: the maps depend on the learned weights. High correlations would mean the maps mostly reflect the input image and architecture.

### Caveats

- Maps are only 7 × 7 or 14 × 14 cells, so region results are approximate: each eye region covers only one or two cells of a CNN map.
- Edit-difference maps compare each edited image with the same face re-rendered with no edit (`_none.jpg`). The editing pipeline re-renders the whole face, so hair texture changes everywhere too. Treat "energy in the edited area" as a rough measure.
- Random Forest and XGBoost cannot be explained with Grad-CAM directly. They only see the backbone's features, so the backbone's map is the closest proxy.
- All numbers come from a single trained model per backbone; differences of a few points between models may not hold across retraining.

### `explain.py` options

| Option | Default | Description |
|---|---|---|
| `--models` | all four | Subset of `efficientnet resnet deit vit` |
| `--splits` | `test cross_eval` | Image sets for `compute`, `regions` and `analyze` |
| `--per_class` | see above | Images per class (0 = all) |
| `--out` | `results/gradcam` | Figures and tables |
| `--cache` | `data/gradcam` | Saved maps and regions |
| `--batch_size` | 32 | Lower it if the GPU runs out of memory |
| `--num_workers` | 4 | Data-loading processes |
| `--grid` | 112 | Resolution of region masks and the region analysis |
| `--blur_sigma` | 8.0 | Blur strength (pixels at 224 px) used to remove content |
| `--seed` | 42 | Seed for sampling and random baselines |

---

## Configuration

All training hyperparameters are in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `BATCH_SIZE` | 32 | Training batch size |
| `NUM_EPOCHS` | 20 | Total training epochs |
| `LEARNING_RATE` | 1e-4 | CNN learning rate after backbone unfreeze |
| `TRANSFORMER_LEARNING_RATE` | 5e-5 | Transformer learning rate after backbone unfreeze |
| `UNFREEZE_AFTER` | 5 | Epochs before unfreezing backbone |
| `TRAIN_RATIO` | 0.70 | Person-level train split |
| `VAL_RATIO` | 0.15 | Person-level val split |
| `RF_N_ESTIMATORS` | 300 | Random Forest trees |
| `XGB_N_ESTIMATORS` | 300 | XGBoost rounds |
| `SEED` | 42 | Seed for splits, sampling and training |

## Models Compared

| Model | Type | Parameters | Feature Dim |
|---|---|---|---|
| EfficientNet-B0 | End-to-end CNN | 5.3M | 1280 |
| ResNet-50 | End-to-end CNN | 25M | 2048 |
| DeiT-Small | End-to-end Transformer | 22M | 384 |
| ViT-Base | End-to-end Transformer | 86M | 768 |
| RF + {backbone} | Ensemble on extracted features | backbone + RF | per backbone |
| XGBoost + {backbone} | Ensemble on extracted features | backbone + XGB | per backbone |

## Dataset Summary

| Class | Source | Description |
|---|---|---|
| Real | Dataset A `real_vs_fake/real/` + dataset B `_orig.jpg` | Unmanipulated FFHQ and CelebA-HQ face photos |
| Photoshopped | Dataset B edits | Facial edits: smile, age, expression, purple hair and "Taylor Swift" changes (12 types). Dataset B's two partitions are pooled before splitting, so every edit type appears in training |
| AI-generated | Dataset A `real_vs_fake/fake/` | StyleGAN-generated synthetic faces |

## Data sources and citations

| Dataset | Where | Used for |
|---|---|---|
| A. 140k Real and Fake Faces | Kaggle `xhlulu/140k-real-and-fake-faces` | real + AI-generated classes |
| B. CelebHQ-FM | github.com/stresearch/face-manipulation-datasets | photoshopped class (+ extra real images) |
| C. Photoshopped Faces | Kaggle `tbourton/photoshopped-faces` | optional; read by the script, but none of its images are selected (Step 4) |
| AI Face Dataset 3000 | Kaggle `shavaizbutt/ai-face-dataset-3000-images` | cross-dataset AI faces |
| CelebA-HQ resized 256×256 | Kaggle `badasstechie/celebahq-resized-256x256` | cross-dataset real faces |
| YuNet face detector | github.com/opencv/opencv_zoo | face regions for the Grad-CAM analysis |

Dataset B asks to be cited as: B. DeCann and K. Trapeznikov, *Comprehensive Dataset of Face Manipulations for Development and Evaluation of Forensic Tools*, arXiv:2208.11776, 2022 (CC BY 4.0).

Methods: R. R. Selvaraju et al., *Grad-CAM*, ICCV 2017. V. Petsiuk et al., *RISE* (deletion metric), BMVC 2018. J. Adebayo et al., *Sanity Checks for Saliency Maps*, NeurIPS 2018.
