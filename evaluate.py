"""
Evaluate and compare all trained models; generate visualisations.

Outputs (in results/comparison/):
  - confusion matrix per model
  - model_comparison.png  — bar chart of accuracy + macro-F1
  - gradcam_<model>.png   — Grad-CAM (CNN only)
  - summary table printed to stdout

Usage
─────
    python evaluate.py --backbone efficientnet
    python evaluate.py --backbone resnet --gradcam
    python evaluate.py --backbone deit
    python evaluate.py --backbone vit
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import config
from dataset import get_dataloaders
from models.efficientnet import EfficientNetClassifier
from models.resnet import ResNetClassifier
from models.deit import DeiTSmallClassifier
from models.vit import ViTBaseClassifier
from models.ensemble import load_model
from train_cnn import evaluate as backbone_evaluate
from utils import (
    compute_metrics, plot_confusion_matrix, plot_model_comparison,
    plot_accuracy_vs_time, set_seed,
)


# ── MODEL REGISTRY ───────────────────────────────────────────────────────────

MODEL_MAP = {
    "efficientnet": {
        "class": EfficientNetClassifier,
        "img_size": config.EFFICIENTNET_SIZE,
    },
    "resnet": {
        "class": ResNetClassifier,
        "img_size": config.RESNET_SIZE,
    },
    "deit": {
        "class": DeiTSmallClassifier,
        "img_size": config.DEIT_SIZE,
    },
    "vit": {
        "class": ViTBaseClassifier,
        "img_size": config.VIT_SIZE,
    },
}


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate all models.")
    p.add_argument(
        "--backbone",
        choices=list(MODEL_MAP.keys()) + ["all"],
        default="all",
    )
    p.add_argument("--gradcam", action="store_true")
    p.add_argument("--n_gradcam", type=int, default=6)
    return p.parse_args()


# ── Grad-CAM (CNN only) ──────────────────────────────────────────────────────

def supports_gradcam(name):
    return name in ["efficientnet", "resnet"]


def get_gradcam_layer(model, name):
    if name == "efficientnet":
        return model.backbone.blocks[-1]
    elif name == "resnet":
        return model.backbone.layer4[-1]
    else:
        return None


def gradcam_visualise(model, loader, device, name, save_dir, n=6):
    if not supports_gradcam(name):
        print(f"[SKIP] Grad-CAM not supported for {name}")
        return

    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError:
        print("[SKIP] pip install grad-cam")
        return

    layer = get_gradcam_layer(model, name)
    cam = GradCAM(model=model, target_layers=[layer])

    images, labels = next(iter(loader))
    images = images[:n].to(device)
    labels = labels[:n]

    targets = [ClassifierOutputTarget(l.item()) for l in labels]
    cams = cam(input_tensor=images, targets=targets)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    imgs = images.cpu().numpy().transpose(0, 2, 3, 1)
    imgs = np.clip(imgs * std + mean, 0, 1)

    fig = plt.figure(figsize=(3 * n, 6))
    gs = gridspec.GridSpec(2, n)

    for i in range(n):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(imgs[i])
        ax.axis("off")

        cam_img = show_cam_on_image(imgs[i], cams[i], use_rgb=True)
        ax2 = fig.add_subplot(gs[1, i])
        ax2.imshow(cam_img)
        ax2.axis("off")

    save_path = save_dir / f"gradcam_{name}.png"
    plt.savefig(save_path)
    plt.close()
    print(f"Saved {save_path}")


# ── Parameter counting ───────────────────────────────────────────────────────

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ── Backbone evaluation ───────────────────────────────────────────────────────

def eval_backbone(name, device, criterion, timing_runs=3):
    ckpt = Path(config.CHECKPOINT_DIR) / f"{name}_best.pth"
    if not ckpt.exists():
        print(f"[SKIP] {name} not found")
        return None

    cfg = MODEL_MAP[name]
    ModelCls = cfg["class"]
    img_size = cfg["img_size"]

    loaders, _ = get_dataloaders(image_size=img_size)

    model = ModelCls(num_classes=config.NUM_CLASSES, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    # Warm-up pass (avoids cold-start overhead in timing)
    with torch.no_grad():
        warmup_batch = next(iter(loaders["test"]))[0][:1].to(device)
        model(warmup_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # First run: collect predictions + timing
    t0 = time.perf_counter()
    _, acc, preds, labels, probs = backbone_evaluate(
        model, loaders["test"], criterion, device
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = [time.perf_counter() - t0]

    # Additional runs: timing only (predictions are identical)
    for _ in range(timing_runs - 1):
        t0 = time.perf_counter()
        backbone_evaluate(model, loaders["test"], criterion, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    inference_time = np.median(times)

    metrics = compute_metrics(labels, preds, probs, config.CLASSES)
    n_images = len(labels)
    metrics["inference_time_s"] = inference_time
    metrics["throughput_img_s"] = n_images / inference_time
    metrics["params"] = count_parameters(model)
    metrics["n_images"] = n_images
    metrics["timing_runs"] = timing_runs
    metrics["timing_all_s"] = times

    return model, loaders, metrics


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(config.RESULTS_DIR) / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    summary = []

    backbones = list(MODEL_MAP.keys()) if args.backbone == "all" else [args.backbone]

    for backbone in backbones:
        print(f"\n{'='*60}")
        print(f"Backbone: {backbone}")
        print(f"{'='*60}")

        # ── Backbone ─────────────────────────────────────────────────────────
        result = eval_backbone(backbone, device, criterion)

        if result:
            model, loaders, metrics = result

            print(metrics["report"])
            times_str = ", ".join(f"{t:.2f}s" for t in metrics["timing_all_s"])
            print(f"  Inference: {metrics['inference_time_s']:.2f}s median "
                  f"over {metrics['timing_runs']} runs [{times_str}], "
                  f"{metrics['throughput_img_s']:.1f} img/s, "
                  f"{metrics['params']/1e6:.1f}M params")

            summary.append({
                "model": backbone,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "auc_macro": metrics["auc_macro"],
                "inference_time_s": metrics["inference_time_s"],
                "throughput_img_s": metrics["throughput_img_s"],
                "params": metrics["params"],
            })

            plot_confusion_matrix(
                metrics["labels"],
                metrics["preds"],
                config.CLASSES,
                title=backbone,
                save_path=out_dir / f"cm_{backbone}.png",
            )

            if args.gradcam:
                gradcam_visualise(
                    model, loaders["test"], device, backbone, out_dir
                )

        # ── Ensemble ─────────────────────────────────────────────────────────
        feat_dir = Path(config.FEAT_DIR) / backbone
        if feat_dir.exists() and result:
            X_test = np.load(feat_dir / "test_features.npy")
            y_test = np.load(feat_dir / "test_labels.npy")
            backbone_time = metrics["inference_time_s"]

            for name in ["random_forest", "xgboost"]:
                ckpt = Path(config.CHECKPOINT_DIR) / f"{name}_{backbone}.joblib"
                if not ckpt.exists():
                    continue

                clf = load_model(ckpt)
                timing_runs = 3

                # Warm-up
                clf.predict(X_test[:1])

                # Time head prediction over multiple runs
                head_times = []
                for _ in range(timing_runs):
                    t0 = time.perf_counter()
                    preds = clf.predict(X_test)
                    probs = clf.predict_proba(X_test)
                    head_times.append(time.perf_counter() - t0)

                head_time = np.median(head_times)
                total_time = backbone_time + head_time
                n_images = len(y_test)

                ens_metrics = compute_metrics(
                    y_test.tolist(), preds.tolist(), probs.tolist(), config.CLASSES
                )

                full_name = f"{name}+{backbone}"
                print(f"\n  {full_name}: "
                      f"{total_time:.2f}s total "
                      f"(backbone {backbone_time:.2f}s + head {head_time:.3f}s), "
                      f"{n_images / total_time:.1f} img/s")

                summary.append({
                    "model": full_name,
                    "accuracy": ens_metrics["accuracy"],
                    "macro_f1": ens_metrics["macro_f1"],
                    "auc_macro": ens_metrics["auc_macro"],
                    "inference_time_s": total_time,
                    "throughput_img_s": n_images / total_time,
                    "params": metrics["params"],
                })

    # ── Summary ───────────────────────────────────────────────────────────────
    summary.sort(key=lambda x: -x["accuracy"])

    print(f"\n{'='*84}")
    print("MODEL COMPARISON")
    print(f"{'='*84}")
    print(f"{'Model':<30s} {'Accuracy':>10s} {'Macro-F1':>10s} "
          f"{'Time (s)':>10s} {'Img/s':>10s} {'Params':>12s}")
    print("-" * 84)
    for r in summary:
        print(f"{r['model']:<30s} {r['accuracy']:>10.4f} {r['macro_f1']:>10.4f} "
              f"{r['inference_time_s']:>10.2f} {r['throughput_img_s']:>10.1f} "
              f"{r['params']/1e6:>11.1f}M")

    plot_model_comparison(summary, out_dir / "model_comparison.png")
    plot_accuracy_vs_time(summary, out_dir / "accuracy_vs_time.png")


if __name__ == "__main__":
    main()