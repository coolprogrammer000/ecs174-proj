"""
Cross-dataset evaluation — measure binary detection performance on a never-seen
dataset.

Runs trained CNN + RF/XGBoost ensembles on the cross-eval set produced by
prepare_data_cross.py:

    data/cross_eval/
    ├── ai_generated/   (Kaggle "AI Face Dataset 3000 Images")
    └── real/           (real_vs_fake images NOT used during training)

The trained models are 3-class (real / photoshopped / ai_generated) but the
cross-eval set is binary, so predictions are collapsed to "real vs fake":
any prediction other than `real` counts as `fake`. P(fake) for AUC is
1 − P(real) (sums the two non-real probabilities).

Reported per model
──────────────────
  - Binary accuracy, macro-F1, AUC (real vs fake)
  - TPR on fake (= recall on AI side; what fraction of AI images are flagged)
  - TNR on real (= 1 − FPR; what fraction of real images are kept as real)
  - Per-class prediction distribution (which 3-class label was assigned)
  - Binary confusion matrix → results/cross_eval/cm_<model>.png

Usage
─────
    python evaluate_cross_dataset.py --backbone resnet
    python evaluate_cross_dataset.py --backbone efficientnet --data_dir data/cross_eval
    python evaluate_cross_dataset.py --backbone deit
    python evaluate_cross_dataset.py --backbone vit
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import albumentations as A
import matplotlib.pyplot as plt
from albumentations.pytorch import ToTensorV2

import config
from dataset import IMG_EXTENSIONS
from models.efficientnet import EfficientNetClassifier
from models.resnet import ResNetClassifier
from models.deit import DeiTSmallClassifier
from models.vit import ViTBaseClassifier
from models.ensemble import load_model
from utils import plot_confusion_matrix, set_seed

_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

CROSS_CLASSES = ("real", "ai_generated")   # subfolders expected under data_dir
BINARY_NAMES  = ["real", "fake"]

MODEL_MAP = {
    "efficientnet": (EfficientNetClassifier, config.EFFICIENTNET_SIZE),
    "resnet":       (ResNetClassifier,       config.RESNET_SIZE),
    "deit":         (DeiTSmallClassifier,    config.DEIT_SIZE),
    "vit":          (ViTBaseClassifier,      config.VIT_SIZE),
}


# ── Dataset (binary: real + ai_generated) ────────────────────────────────────

class CrossEvalDataset(Dataset):
    """Loads data_dir/{real,ai_generated}/. Labels are in the model's
    3-class index space (real=0, ai_generated=2) so they line up directly
    with model outputs without remapping."""

    def __init__(self, data_dir: Path, image_size: int):
        self.transform = A.Compose([
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=_MEAN, std=_STD),
            ToTensorV2(),
        ])

        self.samples: List[Tuple[Path, int]] = []
        for cls in CROSS_CLASSES:
            cls_dir = data_dir / cls
            if not cls_dir.exists():
                raise FileNotFoundError(
                    f"Missing {cls_dir}. Run  python prepare_data_cross.py  first."
                )
            label = config.CLASS_TO_IDX[cls]
            paths: List[Path] = []
            for ext in IMG_EXTENSIONS:
                paths.extend(cls_dir.glob(ext))
            if not paths:
                raise RuntimeError(f"No images found in {cls_dir}")
            self.samples.extend((p, label) for p in paths)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = np.array(Image.open(path).convert("RGB"))
        return self.transform(image=img)["image"], label

    def class_counts(self) -> Dict[str, int]:
        counts = {c: 0 for c in CROSS_CLASSES}
        for _, lbl in self.samples:
            for c, i in config.CLASS_TO_IDX.items():
                if i == lbl and c in counts:
                    counts[c] += 1
        return counts


# ── Inference helpers ────────────────────────────────────────────────────────

@torch.no_grad()
def cnn_predict(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for images, labels in tqdm(loader, desc="  CNN", leave=False):
        images = images.to(device)
        logits = model(images)
        probs  = torch.softmax(logits, dim=1)
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(labels.tolist())
        all_probs.extend(probs.cpu().tolist())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


@torch.no_grad()
def extract_features(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats, all_labels = [], []
    for images, labels in tqdm(loader, desc="  feat", leave=False):
        images = images.to(device)
        feats.append(model.extract_features(images).cpu().numpy())
        all_labels.extend(labels.tolist())
    return np.concatenate(feats), np.array(all_labels)


# ── Binary collapse + metrics ────────────────────────────────────────────────

def _to_binary(arr: np.ndarray) -> np.ndarray:
    """real → 0, anything else → 1 (fake)."""
    return (arr != config.CLASS_TO_IDX["real"]).astype(int)


def _p_fake(probs: np.ndarray) -> np.ndarray:
    """P(fake) = 1 − P(real). Sums all non-real probability mass."""
    return 1.0 - probs[:, config.CLASS_TO_IDX["real"]]


def compute_binary(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> Dict:
    y_true_bin = _to_binary(labels)
    y_pred_bin = _to_binary(preds)
    p_fake     = _p_fake(probs)

    acc = accuracy_score(y_true_bin, y_pred_bin)
    f1  = f1_score(y_true_bin, y_pred_bin, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y_true_bin, p_fake)
    except ValueError:
        auc = float("nan")

    cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")   # recall on fake
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")   # specificity on real

    # Per-ground-truth-class breakdown of the 3-class predictions, for context
    per_class_pred = {}
    for cls, idx in config.CLASS_TO_IDX.items():
        if cls not in CROSS_CLASSES:
            continue
        mask = labels == idx
        n = int(mask.sum())
        if n == 0:
            continue
        sub = preds[mask]
        per_class_pred[cls] = {
            cname: int((sub == cidx).sum())
            for cname, cidx in config.CLASS_TO_IDX.items()
        }
        per_class_pred[cls]["_n"] = n

    return {
        "n":              int(len(labels)),
        "accuracy":       acc,
        "macro_f1":       f1,
        "auc":            auc,
        "tpr_fake":       float(tpr),
        "tnr_real":       float(tnr),
        "tn":             int(tn), "fp": int(fp),
        "fn":             int(fn), "tp": int(tp),
        "per_class_pred": per_class_pred,
        "report":         classification_report(
            y_true_bin, y_pred_bin, target_names=BINARY_NAMES, zero_division=0
        ),
        "y_true_bin":     y_true_bin.tolist(),
        "y_pred_bin":     y_pred_bin.tolist(),
    }


def print_model_metrics(name: str, m: Dict) -> None:
    print(f"\n[{name}]  n={m['n']}")
    print(m["report"])
    print(f"  accuracy={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  AUC={m['auc']:.4f}")
    print(f"  TPR(fake)={m['tpr_fake']:.4f}   TNR(real)={m['tnr_real']:.4f}")
    print(f"  Confusion (binary): TN={m['tn']}  FP={m['fp']}  FN={m['fn']}  TP={m['tp']}")
    print("  3-class predictions per ground-truth class:")
    for gt_cls, dist in m["per_class_pred"].items():
        n = dist["_n"]
        bits = "  ".join(
            f"{c}={dist[c]:>4}({dist[c]/n:.0%})" for c in config.CLASSES
        )
        print(f"    gt={gt_cls:<14} (n={n})  {bits}")


# ── Plot ─────────────────────────────────────────────────────────────────────

def plot_summary_bars(summary: List[Dict], save_path: Path) -> None:
    """Grouped bar: accuracy / TPR(fake) / TNR(real) per model."""
    names   = [r["model"] for r in summary]
    metrics = [("accuracy", "Binary accuracy"),
               ("tpr_fake", "TPR (fake recall)"),
               ("tnr_real", "TNR (real specificity)"),
               ("auc",      "AUC")]

    x = np.arange(len(names))
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(names)), 5))
    for i, (key, label) in enumerate(metrics):
        vals = [r[key] for r in summary]
        ax.bar(x + i * width, vals, width, label=label)

    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Cross-dataset evaluation (binary: real vs fake)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved chart → {save_path}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Cross-dataset evaluation (binary).")
    p.add_argument("--backbone", choices=list(MODEL_MAP.keys()), default="resnet")
    p.add_argument("--data_dir", type=Path, default=Path("data/cross_eval"))
    p.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    return p.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(config.RESULTS_DIR) / "cross_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    ModelCls, img_size = MODEL_MAP[args.backbone]

    ds = CrossEvalDataset(args.data_dir, img_size)
    print(f"Loaded {len(ds)} images from {args.data_dir}: {ds.class_counts()}")
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=torch.cuda.is_available(),
    )

    # CNN backbone
    ckpt = Path(config.CHECKPOINT_DIR) / f"{args.backbone}_best.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"No checkpoint: {ckpt}")
    cnn = ModelCls(num_classes=config.NUM_CLASSES, pretrained=False).to(device)
    cnn.load_state_dict(torch.load(ckpt, map_location=device))

    summary: List[Dict] = []

    # ── CNN ──────────────────────────────────────────────────────────────────
    labels, preds, probs = cnn_predict(cnn, loader, device)
    m = compute_binary(labels, preds, probs)
    print_model_metrics(args.backbone, m)
    plot_confusion_matrix(
        m["y_true_bin"], m["y_pred_bin"], BINARY_NAMES,
        title=f"{args.backbone} (cross-dataset, binary)",
        save_path=out_dir / f"cm_{args.backbone}.png",
    )
    summary.append({
        "model": args.backbone,
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "auc": m["auc"],
        "tpr_fake": m["tpr_fake"], "tnr_real": m["tnr_real"],
        "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
        "per_class_pred": m["per_class_pred"],
    })

    # ── Ensembles (need features from this dataset, not cached ones) ─────────
    feats, feat_labels = None, None
    for ens_name in ("random_forest", "xgboost"):
        ens_ckpt = Path(config.CHECKPOINT_DIR) / f"{ens_name}_{args.backbone}.joblib"
        if not ens_ckpt.exists():
            print(f"\n[SKIP] {ens_ckpt.name} not found")
            continue

        if feats is None:
            print("\nExtracting features for ensembles…")
            feats, feat_labels = extract_features(cnn, loader, device)

        clf = load_model(ens_ckpt)
        ens_preds = clf.predict(feats)
        ens_probs = clf.predict_proba(feats)
        m = compute_binary(feat_labels, ens_preds, ens_probs)
        full_name = f"{ens_name}+{args.backbone}"
        print_model_metrics(full_name, m)
        plot_confusion_matrix(
            m["y_true_bin"], m["y_pred_bin"], BINARY_NAMES,
            title=f"{full_name} (cross-dataset, binary)",
            save_path=out_dir / f"cm_{ens_name}_{args.backbone}.png",
        )
        summary.append({
            "model": full_name,
            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "auc": m["auc"],
            "tpr_fake": m["tpr_fake"], "tnr_real": m["tnr_real"],
            "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
            "per_class_pred": m["per_class_pred"],
        })

    # ── Persist ──────────────────────────────────────────────────────────────
    with open(out_dir / f"summary_{args.backbone}.json", "w") as f:
        json.dump(summary, f, indent=2)
    plot_summary_bars(summary, out_dir / f"metrics_{args.backbone}.png")

    print("\nCROSS-DATASET SUMMARY (binary: real vs fake)")
    print(f"{'model':<30s} {'acc':>8s} {'F1':>8s} {'AUC':>8s} "
          f"{'TPR(fake)':>11s} {'TNR(real)':>11s}")
    for r in summary:
        print(f"{r['model']:<30s} {r['accuracy']:>8.4f} {r['macro_f1']:>8.4f} "
              f"{r['auc']:>8.4f} {r['tpr_fake']:>11.4f} {r['tnr_real']:>11.4f}")
    print(f"\nAll outputs → {out_dir}")


if __name__ == "__main__":
    main()
