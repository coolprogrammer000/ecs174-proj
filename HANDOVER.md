# Handover: Fake Dating Profile Image Detector

This document is for whoever writes the report. It covers what was built, what every file does, what data is in this folder, and the results with the numbers and figures to use. The step-by-step commands to reproduce everything are in [README.md](README.md).

---

## 1. The project in one paragraph

The project detects fake dating-profile photos. It classifies a face image into three classes: **real**, **photoshopped** (an edited real photo) or **AI-generated**. Twelve models are compared: four pretrained backbones fine-tuned end to end (EfficientNet-B0, ResNet-50, DeiT-Small, ViT-Base), plus a Random Forest and an XGBoost classifier trained on each backbone's features. They are tested three ways: on a held-out test set, under realistic photo degradations (JPEG compression, downscaling), and on two datasets from completely different sources. To go beyond classification, a **Grad-CAM explainability study** then asks where the models look, whether those explanations can be trusted, and whether they explain the failures on unseen data.

---

## 2. What was done

The work was done in two phases.

### Phase 1: classification pipeline (built first)

**Data.** Two public datasets supply every training, validation and test image; a third is downloaded but contributes none (sources and citations in section 8):
- *A. 140k Real and Fake Faces* (Kaggle): 70k real FFHQ photos and 70k StyleGAN faces. These provide the real and AI-generated classes.
- *B. CelebHQ-FM* (face-manipulation research dataset): per-person folders with an original CelebA-HQ photo and several edits made with a GAN-based editing tool. Dataset B's own training persons have five edits (smile, not smile, young, old, surprised). Its test persons have 12: the same five, a weaker version of four of them, and angry, purple hair and "Taylor Swift". `prepare_data_local.py` pools both partitions before splitting, so all 12 edit types appear in our train, val and test splits. These edits make up the whole photoshopped class; the originals are added to the real class.
- *C. Photoshopped Faces* (Kaggle): 1,000 retouched portraits. `prepare_data_local.py` appends them to the training pool after the dataset B edits, but dataset B's 8,892 training edits already fill the training cap (8,754), so **none of them are used**. Leaving the dataset out gives identical splits.

**Splitting.** `prepare_data_local.py` splits dataset B **by person** (70/15/15), so no identity appears in two splits. Classes are then balanced 1:1:1 within each split:

| Split | Per class | Total |
|---|---|---|
| train | 8,754 | 26,262 |
| val | 1,876 | 5,628 |
| test | 1,876 | 5,628 |

**Training.** All four backbones are ImageNet-pretrained (`timm`), take 224 × 224 input, and are trained with two-phase fine-tuning:
- 5 epochs with the backbone frozen (head only, 10× learning rate).
- 15 epochs of full fine-tuning with cosine annealing.

Settings:
- Optimiser: AdamW, weight decay 1e-4, batch size 32, dropout 0.3.
- Learning rate: 1e-4 for the CNNs, 5e-5 for the transformers.
- Training augmentation: random resized crop, horizontal flip, colour jitter, Gaussian blur, Gaussian noise and JPEG compression.
- The checkpoint with the best validation accuracy is kept.

**Ensembles.** Penultimate-layer features from each frozen backbone feed two classifiers, both trained on train + val:
- Random Forest: 300 trees, balanced class weights.
- XGBoost: 300 rounds, depth 6, learning rate 0.05.

**Evaluation.**
- *Test set*: 3-class accuracy, macro-F1 and AUC.
- *Robustness*: the test set re-scored under JPEG quality 50 and 20, downscaling to 50% and 25% then upscaling back, and JPEG 50 combined with 50% downscaling.
- *Cross-dataset*: a binary real-vs-AI set from sources never used in training: 2,997 AI faces from Kaggle "AI Face Dataset 3000" and 2,997 CelebA-HQ portraits. Any non-real prediction counts as "fake".

### Phase 2: Grad-CAM explainability study (added to go beyond classification)

**Research questions**
1. **Where do the models look?** Per class, per photoshop edit type, and for AI faces caught vs missed on the unseen datasets.
2. **Are the explanations faithful?** Does removing what Grad-CAM highlights actually change the prediction?
3. **Do the explanations survive realistic degradations?**

Plus a sanity check: the maps must depend on what the model learned.

**Method**
- *Grad-CAM* (Selvaraju et al., 2017) is implemented for all four backbones in `gradcam_core.py`:
  - EfficientNet: last convolutional features (`bn2`), 7 × 7.
  - ResNet: `layer4`, 7 × 7.
  - DeiT and ViT: tokens entering the last transformer block, 14 × 14.
  - The commonly used transformer layer (`blocks[-1].norm1`) produced all-zero maps for 92% of images with ViT-Base. Moving one block earlier fixed it (0.02% empty). Worth a sentence in the methods.
  - Maps explain the **predicted** class and are normalised to sum to 1, so values read as "share of attention".
- *Face regions.* OpenCV's YuNet face detector gives five landmarks (eyes, nose tip, mouth corners). These define five regions: outside the face (hair, background, neck), skin, eyes (with eyebrows), nose and mouth. A face was found in **100%** of the 11,622 images.
- *Baselines.* Every heatmap number is compared with a **centre blob**: a Gaussian at the image centre with the same spread as the model's average map. Low-resolution Grad-CAM maps tend to be central blobs, so this checks whether a map says more than "the middle of the picture".
- *Faithfulness tests*:
  - **Deletion** (Petsiuk et al., 2018): blur the top 0–60% of pixels ranked by Grad-CAM, and compare with blurring central pixels or random blobs.
  - **Occlusion**: blur one face region at a time; the control blurs the same number of pixels in random blobs.
  - Blurring (Gaussian, σ = 8 px) is used instead of grey paint, so images stay natural-looking.
- *Robustness of maps*: Pearson correlation between a clean image's map and its degraded version's map, for the same predicted class.
- *Sanity check* (Adebayo et al., 2018): re-initialise the head, then the head plus the top layers, and measure the rank correlation with the trained maps.
- *Edit analysis*: each photoshopped test image is compared with the same face re-rendered with no edit (`<id>_none.jpg`). The 20% of pixels that changed most form the "edited area".

Sample sizes:
- Heatmaps, regions and occlusion use **all** 5,628 test images and all 5,994 cross-dataset images.
- Deletion uses 200 images per class, robustness 150 per class and the sanity check 100 per class.

---

## 3. What is in this folder

```
ecs174-proj/
├── README.md, HANDOVER.md, environment.yml, .gitignore
├── *.py, models/*.py           # all code (section 4)
├── results/                    # every figure and table (section 5)
├── checkpoints/                # trained models: 4 backbones (.pth), 8 ensembles (.joblib), YuNet face detector
└── data/
    ├── raw/                    # the three original datasets (~10 GB)
    ├── processed/              # train/val/test split used by every model (~3 GB)
    ├── processed.zip           # the same split, zipped, for sharing
    ├── cross_eval/             # unseen real + AI faces (~4 GB)
    ├── features/               # backbone features for the ensembles
    └── gradcam/                # cached Grad-CAM maps and face regions
```

Because the data and trained models are included, any step can be rerun without downloading or retraining. In the git repository only the code, results and documents are tracked; `data/` and `checkpoints/` are too large for GitHub and are ignored, so share the folder itself (or a zip of it).

---

## 4. What each file does

| File | Purpose |
|---|---|
| `config.py` | All paths, class names and hyperparameters in one place |
| `environment.yml` | Conda environment with the exact package versions used |
| `prepare_data_local.py` | Builds the person-aware, class-balanced train/val/test split from `data/raw/` into `data/processed/` |
| `prepare_data_cross.py` | Downloads the two unseen datasets (Kaggle) and builds `data/cross_eval/` |
| `prepare_data.py` | Older single-source data script; not used by the pipeline |
| `dataset.py` | PyTorch dataset, augmentations and data loaders |
| `models/efficientnet.py`, `resnet.py`, `deit.py`, `vit.py` | The four backbones (pretrained `timm` model + dropout + linear head) |
| `models/ensemble.py` | Random Forest and XGBoost pipelines on backbone features |
| `train_cnn.py` | Two-phase training for EfficientNet-B0 and ResNet-50 |
| `train_transformer.py` | Two-phase training for DeiT-Small and ViT-Base |
| `extract_features.py` | Saves each backbone's penultimate-layer features for every split |
| `train_ensemble.py` | Trains Random Forest and XGBoost on those features |
| `evaluate.py` | Test-set comparison of all 12 models, confusion matrices, inference timing; optional quick Grad-CAM figure |
| `evaluate_robustness.py` | Re-scores each backbone and its ensembles under the six degradations |
| `evaluate_cross_dataset.py` | Binary real-vs-fake evaluation on the unseen datasets |
| `explain.py` | The Grad-CAM study: `compute`, `regions`, `analyze`, `deletion`, `occlusion`, `robustness`, `sanity`, or `all` |
| `gradcam_core.py` | Grad-CAM for CNNs and ViTs, model loading, image lists, map helpers (baselines, masks, blur) |
| `face_regions.py` | Face regions from YuNet landmarks; edited-area maps for photoshopped images |
| `utils.py` | Seeding, metrics, plotting, saving results |

---

## 5. Results

### 5.1 Test set (in-distribution)

| Model | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| EfficientNet-B0 | 99.41% | 99.41% | 0.9999 |
| RF + EfficientNet-B0 | 99.18% | 99.18% | 0.9999 |
| XGBoost + EfficientNet-B0 | 99.29% | 99.29% | 0.9999 |
| ResNet-50 | 99.47% | 99.47% | 0.9999 |
| RF + ResNet-50 | 99.15% | 99.15% | 0.9998 |
| XGBoost + ResNet-50 | 99.20% | 99.20% | 0.9999 |
| DeiT-Small | 99.61% | 99.61% | 1.0000 |
| RF + DeiT-Small | 99.61% | 99.61% | 0.9999 |
| XGBoost + DeiT-Small | 99.59% | 99.59% | 0.9999 |
| ViT-Base | 99.57% | 99.57% | 1.0000 |
| RF + ViT-Base | 99.61% | 99.61% | 0.9999 |
| XGBoost + ViT-Base | 99.63% | 99.63% | 1.0000 |

Every model is above 99%. The test set is too easy to separate the models; the next two tests do.

Figures: `results/comparison/model_comparison.png`, `results/comparison/accuracy_vs_time.png` (accuracy against inference speed), confusion matrices in `results/comparison/` and `results/<model>/`, training curves in `results/<model>/training_curves.png`.

### 5.2 Robustness to degradations (accuracy, backbones)

| Model | Clean | JPEG q50 | JPEG q20 | Resize 0.5× | Resize 0.25× | Combined |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 99.41% | 98.40% | 92.29% | 98.40% | 93.23% | 96.52% |
| ResNet-50 | 99.47% | 97.23% | 83.83% | 98.40% | 91.36% | 95.24% |
| DeiT-Small | 99.61% | 97.89% | 90.07% | 99.13% | 97.23% | 96.66% |
| ViT-Base | 99.57% | 99.11% | 96.39% | 99.45% | 97.96% | 98.83% |

- Heavy JPEG compression (q20) is the hardest condition.
- ViT-Base is the most robust model; ResNet-50 the least.
- The ensembles degrade more than their backbones at JPEG q20: for example 84.2% (RF) and 86.2% (XGBoost) on EfficientNet features against 92.3% for EfficientNet itself, and 77.8% for XGBoost on ResNet features.

Figures: `results/robustness/robustness_<backbone>.png`, and confusion matrices per condition in the same folder.

These accuracies were read from the printed output of `evaluate_robustness.py`. The script saves only figures, so rerun it to regenerate the numbers.

### 5.3 Unseen datasets (binary real vs AI)

| Model | Accuracy | AUC | AI faces caught (TPR) | Real kept (TNR) |
|---|---|---|---|---|
| EfficientNet-B0 | 84.7% | 0.969 | 71.1% | 98.3% |
| RF + EfficientNet-B0 | 83.0% | 0.963 | 67.1% | 99.0% |
| XGBoost + EfficientNet-B0 | 83.4% | 0.966 | 68.3% | 98.6% |
| ResNet-50 | 77.9% | 0.921 | 59.1% | 96.7% |
| RF + ResNet-50 | 74.9% | 0.893 | 54.5% | 95.3% |
| XGBoost + ResNet-50 | 74.7% | 0.890 | 54.2% | 95.2% |
| DeiT-Small | 83.8% | 0.960 | 70.3% | 97.3% |
| RF + DeiT-Small | 85.3% | 0.948 | 74.4% | 96.2% |
| XGBoost + DeiT-Small | 86.8% | 0.952 | 78.2% | 95.5% |
| ViT-Base | 89.8% | 0.986 | 80.7% | 98.9% |
| RF + ViT-Base | 91.8% | 0.983 | 85.1% | 98.6% |
| XGBoost + ViT-Base | 91.8% | 0.982 | 85.6% | 98.0% |

- Accuracy falls from 99%+ to 75–92% on data from new sources.
- Almost all errors are **AI faces passed off as real**: real photos are kept as real 95–99% of the time.
- ViT-based models generalise best; ResNet-based ones worst.

Figures: `results/cross_eval/metrics_<backbone>.png` and `results/cross_eval/cm_<model>.png`, with numbers in `results/cross_eval/summary_<backbone>.json`.

### 5.4 Grad-CAM study

All figures and tables are in `results/gradcam/`. The section "How to read the results" in the README explains each one.

#### RQ1a. Where do the models look? (test set, correct predictions)

Share of Grad-CAM energy per region. The centre-blob baseline is in brackets; a value well above its bracket means the region is singled out.

| Model | Class | Outside face | Skin | Eyes + nose + mouth |
|---|---|---|---|---|
| EfficientNet-B0 | Real | 0.60 [0.34] | 0.30 [0.47] | 0.10 [0.20] |
| EfficientNet-B0 | Photoshopped | 0.33 [0.34] | 0.47 [0.46] | 0.20 [0.19] |
| EfficientNet-B0 | AI-generated | 0.35 [0.33] | 0.45 [0.47] | 0.21 [0.20] |
| ResNet-50 | Real | 0.58 [0.31] | 0.32 [0.48] | 0.10 [0.21] |
| ResNet-50 | Photoshopped | 0.29 [0.31] | 0.49 [0.48] | 0.22 [0.21] |
| ResNet-50 | AI-generated | 0.35 [0.30] | 0.44 [0.48] | 0.20 [0.22] |
| DeiT-Small | Real | 0.59 [0.37] | 0.33 [0.45] | 0.08 [0.18] |
| DeiT-Small | Photoshopped | 0.28 [0.38] | 0.64 [0.44] | 0.09 [0.18] |
| DeiT-Small | AI-generated | 0.89 [0.36] | 0.10 [0.45] | 0.01 [0.19] |
| ViT-Base | Real | 0.87 [0.42] | 0.12 [0.42] | 0.01 [0.16] |
| ViT-Base | Photoshopped | 0.87 [0.43] | 0.11 [0.41] | 0.01 [0.16] |
| ViT-Base | AI-generated | 0.98 [0.42] | 0.02 [0.42] | 0.00 [0.16] |

- **CNNs:** for photoshopped and AI faces the maps match the centre blob almost exactly: the heatmap says little beyond "the middle of the face". For real photos, attention moves outward to hair and background.
- **Transformers:** they look mostly *outside* the face. ViT-Base puts 87–98% of its attention there for every class; DeiT does so for AI faces (89%), and looks at skin for photoshopped faces (64%).
- **No model concentrates its Grad-CAM attention on the eyes, nose or mouth.**

Figures: `region_shares_test.png`, `mean_maps_test.png` (average map per class), `examples_test.png` (the same images explained by all four models), and `region_examples_test.png` (what the face regions look like).

#### RQ1b. Why are unseen AI faces missed?

Share of Grad-CAM energy *outside the face* on the unseen datasets:

| Model | AI caught | AI missed | Real kept |
|---|---|---|---|
| EfficientNet-B0 | 0.41 | 0.59 | 0.62 |
| ResNet-50 | 0.37 | 0.58 | 0.60 |
| DeiT-Small | 0.88 | 0.56 | 0.55 |
| ViT-Base | 0.93 | 0.80 | 0.88 |

The two model families fail in opposite ways:
- **CNNs** catch an AI face when they attend to the face. When their attention drifts to hair and background, the attention pattern looks like the one they use for real photos (0.59 vs 0.62), and they call the image real.
- **Transformers** catch AI faces using evidence outside the face (88–93%). They miss them when their attention moves onto the face, which matches their pattern for real photos.

Figures: `region_shares_cross_eval.png`, `mean_maps_cross_eval.png`, `examples_cross_eval.png` (AI faces that most models missed, next to ones all caught).

#### RQ1c. Photoshop edits

| Edit | n | Recall (Eff / Res / DeiT / ViT) | Energy in edited area (uniform = 0.20) |
|---|---|---|---|
| Taylor Swift | 93 | 100.0 / 100.0 / 100.0 / 100.0 | 0.17 / 0.15 / 0.15 / 0.22 |
| angry | 93 | 100.0 / 100.0 / 100.0 / 100.0 | 0.24 / 0.26 / 0.18 / 0.22 |
| not smile high | 245 | 100.0 / 100.0 / 100.0 / 100.0 | 0.23 / 0.24 / 0.16 / 0.20 |
| not smile low | 93 | 98.9 / 100.0 / 100.0 / 100.0 | 0.25 / 0.27 / 0.19 / 0.17 |
| old high | 245 | 98.4 / 100.0 / 99.2 / 99.6 | 0.18 / 0.17 / 0.18 / 0.24 |
| old low | 93 | 100.0 / 100.0 / 97.8 / 98.9 | 0.17 / 0.16 / 0.16 / 0.25 |
| purple hair | 93 | 100.0 / 100.0 / 100.0 / 100.0 | 0.13 / 0.12 / 0.17 / 0.29 |
| smile high | 245 | 99.6 / 100.0 / 100.0 / 100.0 | 0.24 / 0.24 / 0.17 / 0.18 |
| smile low | 93 | 98.9 / 100.0 / 100.0 / 98.9 | 0.25 / 0.27 / 0.17 / 0.15 |
| surprised | 245 | 100.0 / 100.0 / 100.0 / 99.6 | 0.21 / 0.21 / 0.18 / 0.23 |
| young high | 245 | 98.4 / 100.0 / 99.6 / 99.6 | 0.20 / 0.20 / 0.17 / 0.24 |
| young low | 93 | 98.9 / 100.0 / 97.8 / 97.8 | 0.17 / 0.17 / 0.16 / 0.25 |

- Every edit type is caught 98–100% of the time, and the weak (`low`) edits within 2 points of the strong (`high`) ones. None of the types is unseen: dataset B's partitions are pooled before splitting, so each also appears in training.
- Yet the models' attention in the edited area stays close to what uniform attention would give (0.12–0.29 against 0.20). Even purple hair gets *less* than uniform attention from the CNNs.
- This suggests the models detect a **trace left by the editing tool across the whole image**, not the edit itself. That would also explain why weak edits are caught about as often as strong ones.
- Caveat: the editing tool re-renders the whole face, so the "edited area" is approximate.

Figures: `edit_recall.png`, `edit_attention.png`.

#### RQ2. Are the explanations faithful?

**Deletion.** The score is the average confidence in the original prediction while 0–60% of pixels are blurred; lower means more damage.

| Model | Grad-CAM order | Centre blob | Random blobs |
|---|---|---|---|
| EfficientNet-B0 | 0.689 | 0.773 | 0.666 |
| ResNet-50 | 0.496 | 0.536 | 0.498 |
| DeiT-Small | 0.721 | 0.799 | 0.656 |
| ViT-Base | 0.772 | 0.843 | 0.674 |

Blurring the pixels Grad-CAM ranks highest does more damage than blurring the centre, but **no more than blurring random blobs** (less for the transformers). The evidence the models use is spread across the image, not concentrated where Grad-CAM points.

**Occlusion.** Accuracy drop in percentage points when one region is blurred, with the same-size random blur in brackets. AI-generated class:

| Model | Outside | Skin | Eyes | Nose | Mouth |
|---|---|---|---|---|---|
| EfficientNet-B0 | 94.1 [99.5] | 85.0 [90.5] | **15.6 [3.8]** | 1.0 [0.4] | 4.2 [1.8] |
| ResNet-50 | 78.8 [99.4] | 97.0 [98.0] | **34.8 [7.9]** | 2.2 [1.1] | **16.5 [2.6]** |
| DeiT-Small | 96.9 [99.6] | 37.3 [66.0] | **10.9 [1.1]** | 0.6 [0.3] | 3.4 [0.5] |
| ViT-Base | 96.7 [98.9] | 35.0 [73.5] | **6.9 [1.9]** | 0.7 [0.2] | 3.5 [0.9] |

Photoshopped class:

| Model | Outside | Skin | Eyes | Nose | Mouth |
|---|---|---|---|---|---|
| EfficientNet-B0 | 41.7 [65.9] | -0.6 [27.4] | 0.3 [3.3] | -0.1 [0.9] | 0.1 [1.9] |
| ResNet-50 | 77.3 [99.9] | 71.2 [92.3] | 3.0 [4.7] | 0.0 [0.7] | 0.4 [1.7] |
| DeiT-Small | 12.0 [42.9] | -0.1 [14.8] | 0.5 [0.9] | -0.1 [0.2] | 0.0 [0.4] |
| ViT-Base | 13.5 [38.6] | -0.3 [13.6] | 0.2 [0.9] | -0.1 [0.3] | 0.2 [0.4] |

The real class barely changes (drops of 1 point or less), except EfficientNet-B0, whose real-photo accuracy falls 11.6 points when the skin is blurred (random blur of the same size: -0.5).

- **The eyes are a real cue for spotting AI faces in all four models.** Blurring them costs 7–35 points against 1–8 points for random blur of the same size. For ResNet the mouth matters too (16.5 against 2.6). Yet Grad-CAM gives the eyes, nose and mouth no more than the centre-blob share (RQ1a). **Grad-CAM misses a cue that occlusion reveals.**
- Blurring large regions (outside the face, skin) destroys AI detection, but so does blurring the same amount at random. Their importance comes from their size, consistent with fine image detail being used everywhere.
- For photoshopped images, every region matters less than random blur of the same size: the evidence is global.
- EfficientNet-B0 uses skin texture to recognise real photos.

Figures: `deletion.png`, `occlusion.png` (white dots = same-size random blur).

#### RQ3. Do the explanations survive degradations?

Correlation between each image's clean map and its degraded map (same predicted class; 450 test images):

| Model | JPEG q50 | JPEG q20 | Resize 0.5× | Resize 0.25× | Combined |
|---|---|---|---|---|---|
| EfficientNet-B0 | 0.93 | 0.75 | 0.93 | 0.74 | 0.83 |
| ResNet-50 | 0.86 | 0.62 | 0.85 | 0.66 | 0.76 |
| DeiT-Small | 0.79 | 0.52 | 0.82 | 0.64 | 0.67 |
| ViT-Base | 0.84 | 0.66 | 0.87 | 0.70 | 0.75 |

- The maps are stable under mild degradation (0.79–0.93) and shift substantially under heavy compression or downscaling (0.52–0.75).
- Heavy degradation is also where accuracy drops most (section 5.2): heavy JPEG wipes out the fine detail the models rely on, and their explanations move with it.
- ResNet has both the lowest JPEG q20 accuracy and low map stability.
- DeiT's maps are the least stable, even though its accuracy holds up better than ResNet's.

Figure: `robustness.png`, which shows map similarity and accuracy side by side.

#### Sanity check

Rank correlation between trained maps and maps after destroying learned weights (0 = completely different):

| Model | Head re-initialised | Head + top layers re-initialised |
|---|---|---|
| EfficientNet-B0 | 0.14 | -0.05 |
| ResNet-50 | 0.22 | 0.14 |
| DeiT-Small | 0.04 | 0.05 |
| ViT-Base | 0.16 | 0.09 |

All values are low, so the maps depend on what the models learned and are not artefacts of the input image or architecture. The study passes this check.

Figure: `sanity.png`.

---

## 6. Key messages for the report

1. **Near-perfect in-distribution accuracy hides poor generalisation.** All 12 models exceed 99% on the test set but drop to 75–92% on unseen sources, almost entirely by passing AI faces off as real.
2. **Transformers generalise and resist degradation best** (ViT-Base: 89.8% on unseen data; at least 96.4% accuracy under every degradation).
3. **CNNs and transformers look at different things.** The CNNs' Grad-CAM maps are essentially central blobs; the transformers attend mostly to hair and background.
4. **The attention pattern explains the generalisation failures**, in opposite directions for the two families (RQ1b).
5. **Grad-CAM is only partly faithful for fake detection.** It doesn't beat random blobs in the deletion test, and it misses the eyes, which occlusion shows are a specific cue for AI faces in every model. Fine detail spread across the image matters more than any region Grad-CAM picks out.
6. **Photoshop detection appears to rely on a trace left by the editing tool**, not on the edit: every edit type, weak or strong, is caught 98–100% of the time while attention ignores the edited area.
7. The maps pass the randomisation sanity check, so these patterns come from what the models learned.

---

## 7. Limitations to mention

- One trained model per backbone (no repeated runs), so small differences between models may not hold across retraining.
- Grad-CAM maps are coarse (7 × 7 for the CNNs, 14 × 14 for the transformers); an eye covers one or two cells of a CNN map.
- Face regions are ellipses placed from five landmarks, so they are approximate.
- The "edited area" for photoshop edits is approximate, because the editing tool re-renders the whole face.
- The photoshopped class comes entirely from one editing tool (dataset B), so "photoshopped" may partly mean "made with that tool".
- Every edit type in the test set also appears in training, so the edit analysis cannot show generalisation to new kinds of edit.
- The unseen-data test covers only real vs AI; there is no unseen photoshop dataset.
- Ensembles cannot be explained with Grad-CAM directly; their backbone's map is used as a proxy.
- Deletion and occlusion use blur, which mostly tests reliance on fine detail; other ways of removing content can give different curves.

---

## 8. Data sources and citations

| Dataset | Where | Role |
|---|---|---|
| 140k Real and Fake Faces | Kaggle `xhlulu/140k-real-and-fake-faces` | real (FFHQ) + AI-generated (StyleGAN) |
| CelebHQ-FM | github.com/stresearch/face-manipulation-datasets | photoshopped class + extra real |
| Photoshopped Faces | Kaggle `tbourton/photoshopped-faces` | downloaded, but none of its images are selected (section 2) |
| AI Face Dataset 3000 | Kaggle `shavaizbutt/ai-face-dataset-3000-images` | unseen AI faces |
| CelebA-HQ resized 256×256 | Kaggle `badasstechie/celebahq-resized-256x256` | unseen real faces |
| YuNet face detector | github.com/opencv/opencv_zoo | face regions |

- CelebHQ-FM: B. DeCann and K. Trapeznikov, *Comprehensive Dataset of Face Manipulations for Development and Evaluation of Forensic Tools*, arXiv:2208.11776, 2022 (CC BY 4.0).
- Grad-CAM: R. R. Selvaraju et al., ICCV 2017.
- Deletion metric: V. Petsiuk et al., *RISE*, BMVC 2018.
- Sanity checks: J. Adebayo et al., *Sanity Checks for Saliency Maps*, NeurIPS 2018.
- Backbones: EfficientNet (Tan and Le, 2019), ResNet (He et al., 2016), ViT (Dosovitskiy et al., 2021), DeiT (Touvron et al., 2021).

---

## 9. Suggested report structure

1. **Introduction:** fake dating profiles; the three kinds of fake; the research questions.
2. **Related work:** GAN and fake-face detection, generalisation to unseen generators, saliency methods and their faithfulness.
3. **Data:** the sources (dataset C is downloaded but contributes no images), person-aware splitting, class balance, the unseen datasets.
4. **Methods:** models and training; ensembles; evaluation protocols; Grad-CAM, face regions, baselines, deletion, occlusion, robustness and sanity check.
5. **Results:**
   - Classification: tables 5.1–5.3 with `model_comparison.png`.
   - Explainability: RQ1–RQ3 with `region_shares_test.png`, `region_shares_cross_eval.png`, `examples_cross_eval.png`, `deletion.png`, `occlusion.png`, `robustness.png`, `sanity.png`.
6. **Discussion:** section 6 above.
7. **Limitations:** section 7 above.
8. **Conclusion.**

---

## 10. Reproducing the results

[README.md](README.md) has every command. Everything was run on one RTX 4060 Laptop GPU (8 GB). Approximate times:

| Step | Command | Time |
|---|---|---|
| Training | `train_cnn.py` / `train_transformer.py` | about 45 min (EfficientNet), 1 h (ResNet), 1 h (DeiT), 2.5–3 h (ViT) |
| Grad-CAM study | `python explain.py all` | about 50 minutes |

Everything else takes minutes.

Because this folder already contains the data, trained models and cached maps, you can rerun any single step. For example, `python explain.py analyze` regenerates the Grad-CAM figures in about a minute.

A few older outputs in `results/` aren't produced by the current code:
- `results/cross_eval/pred_dist_*.png` (from an earlier version of the cross-dataset script).
- `results/comparison/gradcam_*.png` (the quick six-image Grad-CAM figure from `evaluate.py --gradcam`; the full study in `results/gradcam/` supersedes it).
