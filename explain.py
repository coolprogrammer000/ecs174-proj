"""
Grad-CAM experiments: where do the fake-face detectors look, are those maps
faithful, and do they explain why the models fail on never-seen faces?

Run the steps in order, or all at once with `python explain.py all`.
Steps 1-2 cache arrays under data/gradcam/; the later steps read those caches.
Figures (.png) and the tables behind them (.csv) go to results/gradcam/.

  1. compute     Grad-CAM maps for every test and cross-dataset image, for all
                 four backbones, for the predicted and the true class
  2. regions     face regions (eyes / nose / mouth / skin / outside) for every
                 image, plus edit-difference maps for photoshopped test images
  3. analyze     RQ1  Where do the models look?
                      mean maps per class; share of Grad-CAM energy per face
                      region vs a centre-blob baseline; per photoshop edit type;
                      caught vs missed AI faces on the cross-dataset set
  4. deletion    RQ2  Are the maps faithful? Blur the top-k% Grad-CAM pixels
                      and compare with blurring random or central pixels
  5. occlusion   RQ2  Cross-check without Grad-CAM: blur one face region at a
                      time and measure the accuracy drop per class
  6. robustness  RQ3  Do the maps stay stable under JPEG / resize degradation?
  7. sanity           Model-randomisation check (Adebayo et al., 2018): maps
                      must change when the learned weights are destroyed

Usage
─────
    python explain.py all                                # full run (GPU recommended)
    python explain.py compute --models efficientnet vit
    python explain.py analyze
    python explain.py deletion --per_class 200
    python explain.py all --per_class 30 --out results/gradcam_trial --cache data/gradcam_trial
"""
from __future__ import annotations

import argparse
import copy
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.lines import Line2D
from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm

import config
import gradcam_core as gc
from face_regions import (
    NO_FACE, REGIONS, FaceRegionMapper, edit_difference, find_unedited, read_square,
)
from utils import set_seed

CLASSES = list(config.CLASSES)
REAL = config.CLASS_TO_IDX["real"]
PHOTOSHOPPED = config.CLASS_TO_IDX["photoshopped"]
AI = config.CLASS_TO_IDX["ai_generated"]
CLASS_LABELS = {"real": "Real", "photoshopped": "Photoshopped", "ai_generated": "AI-generated"}

EDIT_TOP_FRACTION = 0.20      # "edit region" = the 20% of pixels the edit changed most
DELETION_FRACTIONS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]


# ── Plot style (validated categorical palette; one hue for heatmaps) ──────────

MODEL_COLOURS = {
    "efficientnet": "#257de0",   # blue
    "resnet":       "#f47230",   # orange
    "deit":         "#00b894",   # aqua
    "vit":          "#f2a600",   # yellow
}
GROUP_COLOURS = ["#6a4ce2", "#ee7fac", "#008a17"]   # violet, magenta, green
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BASELINE = "#8c8c8c"
_BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _heat_cmap() -> ListedColormap:
    """Single-hue blue ramp whose opacity rises with the value, so low
    attention stays see-through and the face remains visible."""
    stops = np.array([to_rgb(c) for c in _BLUE_RAMP])
    t = np.linspace(0, 1, 256)
    pos = np.linspace(0, 1, len(stops))
    rgb = np.stack([np.interp(t, pos, stops[:, k]) for k in range(3)], axis=1)
    alpha = 0.9 * t ** 0.9
    return ListedColormap(np.concatenate([rgb, alpha[:, None]], axis=1))


HEAT = _heat_cmap()


def style(ax, grid_axis: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def overlay(ax, image: np.ndarray, heat: Optional[np.ndarray], note: str = "") -> None:
    """Grayscale face with a blue Grad-CAM overlay (heat scaled to [0, 1])."""
    gray = image.mean(axis=2) if image.ndim == 3 else image
    ax.imshow(gray, cmap="gray", vmin=0, vmax=1)
    if heat is not None:
        ax.imshow(heat, cmap=HEAT, vmin=0, vmax=1,
                  extent=(-0.5, gray.shape[1] - 0.5, gray.shape[0] - 0.5, -0.5))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if note:
        ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", ha="left",
                fontsize=7, color="white",
                bbox=dict(boxstyle="round,pad=0.2", fc="#191919", ec="none", alpha=0.6))


def grouped_bars(ax, xlabels: Sequence[str], series: Sequence[str], values: np.ndarray,
                 colours: Sequence[str], width: float = 0.8) -> np.ndarray:
    """values: (n_series, n_x). Returns the bar centres, shape (n_series, n_x)."""
    n_s, n_x = values.shape
    w = width / n_s
    x = np.arange(n_x)
    centres = np.zeros((n_s, n_x))
    for i in range(n_s):
        pos = x - width / 2 + w * (i + 0.5)
        ax.bar(pos, values[i], w, color=colours[i], label=series[i],
               edgecolor="white", linewidth=0.8)
        centres[i] = pos
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    return centres


def save_fig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  saved {path}")


def write_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"  saved {path}")


def trapezoid(y: Sequence[float], x: Sequence[float]) -> float:
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum())


# ── Cache files ───────────────────────────────────────────────────────────────

def cams_file(cache: Path, model: str, split: str) -> Path:
    return cache / "cams" / f"{model}_{split}.npz"


def regions_file(cache: Path, split: str) -> Path:
    return cache / "regions" / f"{split}.npz"


def edits_file(cache: Path) -> Path:
    return cache / "regions" / "test_edits.npz"


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def split_available(split: str) -> bool:
    root = gc.split_root(split)
    ok = all((root / c).exists() for c in gc.SPLIT_CLASSES[split])
    if not ok:
        hint = "prepare_data_local.py" if split == "test" else "prepare_data_cross.py"
        print(f"[SKIP] {split}: data not found under {root} (run  python {hint}).")
    return ok


def cam_maps(cams: Dict[str, np.ndarray], key: str = "cam_pred") -> np.ndarray:
    """Stored maps are scaled to max 1 (float16); scale does not matter for
    any analysis, which all normalise the maps themselves."""
    return cams[key].astype(np.float32)


def join_rows(keys: np.ndarray, table_paths: np.ndarray) -> np.ndarray:
    """For each key, its row in table_paths (-1 if absent)."""
    index = {p: i for i, p in enumerate(table_paths.tolist())}
    return np.array([index.get(k, -1) for k in keys.tolist()], dtype=np.int64)


def stratified(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Fixed random subset of row indices, up to per_class rows per label."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if per_class and len(idx) > per_class:
            idx = np.sort(rng.choice(idx, per_class, replace=False))
        rows.append(idx)
    return np.concatenate(rows) if rows else np.array([], dtype=np.int64)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. compute
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_compute(args) -> None:
    device = gc.get_device()
    print(f"Device: {device}")
    summary = []
    for split in args.splits:
        if not split_available(split):
            continue
        items = gc.list_images(split, args.per_class, args.seed)
        paths = np.array([gc.rel_path(p) for p, _ in items])
        labels = np.array([l for _, l in items], dtype=np.int64)
        print(f"\n[{split}] {len(items)} images")

        for name in args.models:
            model, size = gc.load_classifier(name, device)
            cam = gc.GradCAM(model, name)
            loader = gc.make_loader(items, size, args.batch_size, args.num_workers)

            n = len(items)
            preds = np.zeros(n, np.int64)
            probs = np.zeros((n, config.NUM_CLASSES), np.float32)
            store: Dict[str, np.ndarray] = {}
            peaks: Dict[str, np.ndarray] = {}

            for images, lab, idx in tqdm(loader, desc=f"  {name:<12}", leave=False):
                images = images.to(device, non_blocking=True)
                logits, maps = cam(images, {"pred": None, "true": lab})
                idx = idx.numpy()
                preds[idx] = logits.argmax(1).cpu().numpy()
                probs[idx] = torch.softmax(logits, 1).cpu().numpy()
                for key, m in maps.items():
                    if key not in store:
                        store[key] = np.zeros((n,) + m.shape[1:], np.float16)
                        peaks[key] = np.zeros(n, np.float32)
                    peak = m.reshape(len(m), -1).max(1)
                    store[key][idx] = (m / np.maximum(peak, 1e-12)[:, None, None]).astype(np.float16)
                    peaks[key][idx] = peak
            cam.remove()

            out = cams_file(args.cache, name, split)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out, paths=paths, labels=labels, preds=preds, probs=probs,
                cam_pred=store["pred"], cam_pred_peak=peaks["pred"],
                cam_true=store["true"], cam_true_peak=peaks["true"],
                image_size=np.int64(size),
            )

            if split == "test":
                acc = float((preds == labels).mean())
            else:   # binary, as in evaluate_cross_dataset.py
                acc = float(((preds != REAL) == (labels != REAL)).mean())
            empty = float((peaks["pred"] <= 0).mean())
            grid = store["pred"].shape[1]
            print(f"  {name:<12} accuracy={acc:.4f}  map={grid}x{grid}  "
                  f"empty maps={empty:.2%}  -> {out}")
            summary.append({"model": name, "split": split, "n": n,
                            "accuracy": acc, "map_grid": grid, "empty_map_rate": empty})
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_csv(summary, args.out / "compute_summary.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. regions
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_regions(args) -> None:
    mapper = FaceRegionMapper(grid=args.grid)
    for split in args.splits:
        if not split_available(split):
            continue
        items = gc.list_images(split, args.per_class, args.seed)
        n, g = len(items), args.grid
        maps = np.zeros((n, g, g), np.uint8)
        faces = np.full((n, 15), np.nan, np.float32)
        sums = np.zeros((config.NUM_CLASSES, g, g, 3), np.float64)
        counts = np.zeros(config.NUM_CLASSES, np.int64)

        # Decode images in threads (OpenCV releases the GIL), in chunks so memory
        # stays bounded; detection runs in this thread.
        def load(item):
            return read_square(item[0], 320)

        chunk = 256
        with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as pool, \
                tqdm(total=n, desc=f"  regions {split}") as bar:
            for start in range(0, n, chunk):
                for j, bgr in enumerate(pool.map(load, items[start:start + chunk])):
                    i = start + j
                    face = mapper.detect(bgr)
                    maps[i] = mapper.regions(face)
                    if face is not None:
                        faces[i] = face
                    small = cv2.resize(bgr, (g, g), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                    sums[items[i][1]] += small
                    counts[items[i][1]] += 1
                    bar.update(1)

        mean_images = (sums / np.maximum(counts, 1)[:, None, None, None]).astype(np.uint8)
        labels = np.array([l for _, l in items], dtype=np.int64)
        found = ~np.isnan(faces[:, 0])
        out = regions_file(args.cache, split)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out, paths=np.array([gc.rel_path(p) for p, _ in items]), labels=labels,
            maps=maps, faces=faces, found=found, mean_images=mean_images,
        )
        print(f"  [{split}] faces found: " + ", ".join(
            f"{CLASSES[c]} {found[labels == c].mean():.1%}" for c in np.unique(labels)
        ) + f"  -> {out}")
        _plot_region_examples(items, maps, args.out / f"region_examples_{split}.png", args.seed)

        if split == "test":
            _compute_edit_differences(items, args)


def _plot_region_examples(items, maps, path: Path, seed: int) -> None:
    labels = np.array([l for _, l in items])
    rows = stratified(labels, 4, seed)
    colours = np.array([to_rgb(c) for c in ["#9c9c9c", "#f2d1b3", "#257de0", "#00b894", "#ec4647"]])
    fig, axes = plt.subplots(len(np.unique(labels)), 4, figsize=(8, 2.1 * len(np.unique(labels))))
    axes = np.atleast_2d(axes)
    for r, c in enumerate(np.unique(labels)):
        picks = [i for i in rows if labels[i] == c][:4]
        for k, ax in enumerate(axes[r]):
            ax.axis("off")
            if k >= len(picks):
                continue
            i = picks[k]
            g = maps.shape[1]
            img = np.asarray(Image.open(items[i][0]).convert("RGB").resize((g, g))) / 255.0
            m = maps[i]
            if (m == NO_FACE).all():
                ax.imshow(img)
                ax.set_title("no face found", fontsize=7, color=INK2)
            else:
                ax.imshow(0.5 * img + 0.5 * colours[m])
            if k == 0:
                ax.set_title(CLASS_LABELS[CLASSES[c]], fontsize=9, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[i]) for i in range(len(REGIONS))]
    fig.legend(handles, REGIONS, loc="lower center", ncol=len(REGIONS), fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Face regions used in the region analysis", x=0.02, ha="left", fontsize=10)
    save_fig(fig, path)


def _compute_edit_differences(items, args) -> None:
    ps = [(p, l) for p, l in items if l == PHOTOSHOPPED]
    paths, edits, diffs = [], [], []
    missing = 0
    for p, _ in tqdm(ps, desc="  edit differences"):
        unedited, edit = find_unedited(p)
        if unedited is None:      # e.g. Kaggle 'modified' images have no unedited twin
            missing += 1
            continue
        paths.append(gc.rel_path(p))
        edits.append(edit)
        diffs.append(edit_difference(p, unedited, args.grid).astype(np.float16))
    if not paths:
        print("  [edit differences] no photoshopped test images with an unedited twin "
              "(needs data/raw/photoshopped/{train,test}/<id>/<id>_none.jpg); skipped.")
        return
    out = edits_file(args.cache)
    np.savez_compressed(out, paths=np.array(paths), edits=np.array(edits), diffs=np.stack(diffs))
    print(f"  [edit differences] {len(paths)} images, {len(set(edits))} edit types"
          + (f", {missing} without an unedited twin" if missing else "") + f"  -> {out}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. analyze  (RQ1: where do the models look?)
# ═══════════════════════════════════════════════════════════════════════════════

def _distributions(cams, rows, grid) -> torch.Tensor:
    d, _ = gc.to_distribution(gc.upsample(cam_maps(cams)[rows], grid))
    return d


def _region_shares(dist: torch.Tensor, regmaps: np.ndarray) -> np.ndarray:
    R = torch.as_tensor(regmaps.astype(np.int64))
    return torch.stack([(dist * (R == r)).sum((1, 2)) for r in range(len(REGIONS))], 1).numpy()


def _area_shares(regmaps: np.ndarray) -> np.ndarray:
    return np.stack([(regmaps == r).mean((1, 2)) for r in range(len(REGIONS))], 1)


def _test_groups(labels, preds) -> Dict[str, np.ndarray]:
    groups = {CLASS_LABELS[c]: (labels == i) & (preds == labels) for i, c in enumerate(CLASSES)}
    return groups


def _cross_groups(labels, preds) -> Dict[str, np.ndarray]:
    return {
        "AI, caught":    (labels == AI) & (preds != REAL),
        "AI, missed":    (labels == AI) & (preds == REAL),
        "Real, kept":    (labels == REAL) & (preds == REAL),
        "Real, flagged": (labels == REAL) & (preds != REAL),
    }


def cmd_analyze(args) -> None:
    out = args.out
    region_rows, mean_maps = [], {}
    for split in args.splits:
        rf = regions_file(args.cache, split)
        regions = load_npz(rf) if rf.exists() else None
        if regions is None:
            print(f"[{split}] no face regions at {rf} (run  python explain.py regions); "
                  "region statistics skipped.")
        for name in args.models:
            cf = cams_file(args.cache, name, split)
            if not cf.exists():
                print(f"[SKIP] {cf} not found (run  python explain.py compute).")
                continue
            cams = load_npz(cf)
            labels, preds = cams["labels"], cams["preds"]
            groups = (_test_groups if split == "test" else _cross_groups)(labels, preds)

            if regions is not None:
                g = regions["maps"].shape[1]
                reg_rows = join_rows(cams["paths"], regions["paths"])
                usable = (reg_rows >= 0)
                usable[usable] &= regions["found"][reg_rows[usable]]
            else:
                g, reg_rows, usable = 112, None, np.zeros(len(labels), bool)

            all_rows = np.arange(len(labels))
            dist_all = _distributions(cams, all_rows, g)
            sigma = float(gc.spread(dist_all).mean())          # matched centre-blob size
            blob = gc.centre_blob(g, sigma)

            for gname, mask in groups.items():
                rows = np.flatnonzero(mask)
                if len(rows) == 0:
                    continue
                mean_maps[(split, name, gname)] = (dist_all[rows].mean(0).numpy(), len(rows))
                rows = rows[usable[rows]]
                if len(rows) == 0:
                    continue
                regmaps = regions["maps"][reg_rows[rows]]
                shares = _region_shares(dist_all[rows], regmaps)
                centre = _region_shares(blob.expand(len(rows), g, g), regmaps)
                area = _area_shares(regmaps)
                for r, region in enumerate(REGIONS):
                    region_rows.append({
                        "model": name, "split": split, "group": gname, "n": len(rows),
                        "region": region,
                        "share": float(shares[:, r].mean()),
                        "share_sem": float(shares[:, r].std(ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else 0.0,
                        "centre_blob_share": float(centre[:, r].mean()),
                        "area_share": float(area[:, r].mean()),
                    })

    write_csv(region_rows, out / "region_shares.csv")
    _plot_mean_maps(mean_maps, args)
    _plot_region_shares_test(region_rows, args)
    _plot_region_shares_cross(region_rows, args)
    _analyze_edits(args)
    _plot_examples(args)


def _mean_face(args, split: str, cls_idx: int, grid: int) -> Optional[np.ndarray]:
    rf = regions_file(args.cache, split)
    if not rf.exists():
        return None
    img = load_npz(rf)["mean_images"][cls_idx].astype(np.float32) / 255.0
    if img.shape[0] != grid:
        img = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((grid, grid))) / 255.0
    return img


def _plot_mean_maps(mean_maps, args) -> None:
    for split, cols in (("test", [CLASS_LABELS[c] for c in CLASSES]),
                        ("cross_eval", ["Real, kept", "AI, caught", "AI, missed"])):
        models = [m for m in args.models if any((split, m, c) in mean_maps for c in cols)]
        if not models:
            continue
        fig, axes = plt.subplots(len(models), len(cols), figsize=(2.2 * len(cols), 2.2 * len(models)),
                                 squeeze=False)
        for r, name in enumerate(models):
            for c, gname in enumerate(cols):
                ax = axes[r, c]
                entry = mean_maps.get((split, name, gname))
                if entry is None:
                    ax.axis("off")
                    continue
                m, n = entry
                cls = {"Real": REAL, "Photoshopped": PHOTOSHOPPED}.get(gname.split(",")[0], AI)
                face = _mean_face(args, split, cls, m.shape[0])
                face = face if face is not None else np.full(m.shape + (3,), 0.5)
                overlay(ax, face, m / max(m.max(), 1e-12), f"n={n}")
                if r == 0:
                    ax.set_title(gname, fontsize=9)
                if c == 0:
                    ax.set_ylabel(gc.MODEL_LABELS[name], fontsize=9, color=INK)
        title = ("Mean Grad-CAM map per class (correct predictions, test set)" if split == "test"
                 else "Mean Grad-CAM map on never-seen faces (cross-dataset set)")
        fig.suptitle(title + "\nEach panel is scaled to its own maximum; background = mean face of the class",
                     x=0.02, ha="left", fontsize=10)
        fig.tight_layout()
        save_fig(fig, args.out / f"mean_maps_{split}.png")


def _plot_region_shares_test(rows, args) -> None:
    rows = [r for r in rows if r["split"] == "test"]
    if not rows:
        return
    groups = [CLASS_LABELS[c] for c in CLASSES if any(r["group"] == CLASS_LABELS[c] for r in rows)]
    models = [m for m in args.models if any(r["model"] == m for r in rows)]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.3 * len(groups), 3.6), sharey=True, squeeze=False)
    ymax = max(r["share"] for r in rows) * 1.18
    for ax, gname in zip(axes[0], groups):
        vals = np.zeros((len(models), len(REGIONS)))
        centre = np.zeros_like(vals)
        for r in rows:
            if r["group"] == gname and r["model"] in models:
                i, j = models.index(r["model"]), REGIONS.index(r["region"])
                vals[i, j], centre[i, j] = r["share"], r["centre_blob_share"]
        pos = grouped_bars(ax, REGIONS, [gc.MODEL_LABELS[m] for m in models], vals,
                           [MODEL_COLOURS[m] for m in models])
        ax.scatter(pos.ravel(), centre.ravel(), s=14, facecolor="white", edgecolor=INK,
                   linewidth=0.8, zorder=3)
        ax.set_title(gname, loc="left")
        ax.set_ylim(0, ymax)
        style(ax)
    axes[0, 0].set_ylabel("Share of Grad-CAM energy")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                          markeredgecolor=INK, markersize=5))
    labels.append("Centre-blob baseline")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Where the models look, by face region (correct predictions, test set)",
                 x=0.01, y=1.13, ha="left", fontsize=10)
    fig.tight_layout()
    save_fig(fig, args.out / "region_shares_test.png")


def _plot_region_shares_cross(rows, args) -> None:
    rows = [r for r in rows if r["split"] == "cross_eval"]
    groups = ["AI, caught", "AI, missed", "Real, kept"]
    models = [m for m in args.models if any(r["model"] == m for r in rows)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.4), sharey=True, squeeze=False)
    ymax = max(r["share"] for r in rows) * 1.15
    for ax, name in zip(axes[0], models):
        vals = np.full((len(groups), len(REGIONS)), np.nan)
        for r in rows:
            if r["model"] == name and r["group"] in groups:
                vals[groups.index(r["group"]), REGIONS.index(r["region"])] = r["share"]
        grouped_bars(ax, REGIONS, groups, np.nan_to_num(vals), GROUP_COLOURS)
        ax.set_title(gc.MODEL_LABELS[name], loc="left")
        ax.set_ylim(0, ymax)
        ax.tick_params(axis="x", labelrotation=30)
        style(ax)
    axes[0, 0].set_ylabel("Share of Grad-CAM energy")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(groups), bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("Never-seen faces: where the models look when they catch vs miss AI faces",
                 x=0.01, y=1.14, ha="left", fontsize=10)
    fig.tight_layout()
    save_fig(fig, args.out / "region_shares_cross_eval.png")


def _analyze_edits(args) -> None:
    ef = edits_file(args.cache)
    if not ef.exists():
        print(f"[SKIP] edit-type analysis: {ef} not found (run  python explain.py regions).")
        return
    edits = load_npz(ef)
    rf = regions_file(args.cache, "test")
    regions = load_npz(rf) if rf.exists() else None
    rows = []
    for name in args.models:
        cf = cams_file(args.cache, name, "test")
        if not cf.exists():
            continue
        cams = load_npz(cf)
        cam_rows = join_rows(edits["paths"], cams["paths"])
        keep = cam_rows >= 0
        if not keep.any():
            continue
        e_rows, c_rows = np.flatnonzero(keep), cam_rows[keep]
        g = edits["diffs"].shape[1]
        dist = _distributions(cams, c_rows, g)
        diff = torch.as_tensor(edits["diffs"][e_rows].astype(np.float32))
        edit_region = gc.top_fraction_mask(diff, EDIT_TOP_FRACTION)
        share_in_edit = (dist * edit_region).sum((1, 2)).numpy()
        blob = gc.centre_blob(g, float(gc.spread(dist).mean()))
        centre_in_edit = (blob * edit_region).sum((1, 2)).numpy()
        preds = cams["preds"][c_rows]
        if regions is not None:
            reg_rows = join_rows(cams["paths"][c_rows], regions["paths"])
            ok = reg_rows >= 0
            ok[ok] &= regions["found"][reg_rows[ok]]
            regmaps = regions["maps"][np.where(ok, reg_rows, 0)]
            if regmaps.shape[1] != g:
                regmaps = F.interpolate(torch.as_tensor(regmaps).unsqueeze(1).float(),
                                        size=(g, g), mode="nearest").squeeze(1).byte().numpy()
            shares = _region_shares(dist, regmaps)
        else:
            ok, shares = np.zeros(len(c_rows), bool), np.zeros((len(c_rows), len(REGIONS)))
        for edit in sorted(set(edits["edits"][e_rows].tolist())):
            m = edits["edits"][e_rows] == edit
            row = {
                "model": name, "edit": edit, "n": int(m.sum()),
                "recall_photoshopped": float((preds[m] == PHOTOSHOPPED).mean()),
                "flagged_as_fake": float((preds[m] != REAL).mean()),
                "share_in_edit_region": float(share_in_edit[m].mean()),
                "centre_blob_in_edit_region": float(centre_in_edit[m].mean()),
                "uniform_in_edit_region": EDIT_TOP_FRACTION,
            }
            mr = m & ok
            for r, region in enumerate(REGIONS):
                row[f"share_{region}"] = float(shares[mr, r].mean()) if mr.any() else float("nan")
            rows.append(row)
    write_csv(rows, args.out / "edit_types.csv")
    if not rows:
        return

    models = [m for m in args.models if any(r["model"] == m for r in rows)]
    edit_names = sorted({r["edit"] for r in rows},
                        key=lambda e: -np.mean([r["recall_photoshopped"] for r in rows if r["edit"] == e]))
    for key, ylabel, fname, title, ref in (
        ("recall_photoshopped", "Recall (predicted photoshopped)", "edit_recall.png",
         "Which photoshop edits the models catch (test set)", None),
        ("share_in_edit_region", "Grad-CAM energy in edited area", "edit_attention.png",
         "Do the models look where the edit changed the face? (top 20% changed pixels)",
         EDIT_TOP_FRACTION),
    ):
        vals = np.full((len(models), len(edit_names)), np.nan)
        for r in rows:
            vals[models.index(r["model"]), edit_names.index(r["edit"])] = r[key]
        fig, ax = plt.subplots(figsize=(max(8, 0.85 * len(edit_names) + 2), 3.6))
        grouped_bars(ax, [e.replace("_", " ") for e in edit_names],
                     [gc.MODEL_LABELS[m] for m in models], np.nan_to_num(vals),
                     [MODEL_COLOURS[m] for m in models])
        if ref is not None:
            ax.axhline(ref, color=BASELINE, linestyle="--", linewidth=1)
            ax.text(len(edit_names) - 0.5, ref, " uniform attention", va="bottom", ha="right",
                    fontsize=7, color=INK2)
        ax.set_ylim(0, 1.05 if key.startswith("recall") else max(np.nanmax(vals) * 1.2, ref or 0))
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=30)
        style(ax)
        ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.15))
        ax.set_title(title, loc="left", pad=38)
        save_fig(fig, args.out / fname)


def _plot_examples(args) -> None:
    """Qualitative grid: the same images explained by every model."""
    for split in args.splits:
        models = [m for m in args.models if cams_file(args.cache, m, split).exists()]
        if not models:
            continue
        cams = {m: load_npz(cams_file(args.cache, m, split)) for m in models}
        base = cams[models[0]]
        labels = base["labels"]
        all_preds = np.stack([cams[m]["preds"] for m in models])
        rng = np.random.default_rng(args.seed)
        picks: List[tuple] = []
        if split == "test":
            for c in range(config.NUM_CLASSES):
                idx = np.flatnonzero((labels == c) & (all_preds == labels).all(0))
                picks += [(i, CLASS_LABELS[CLASSES[c]]) for i in rng.choice(idx, min(2, len(idx)), replace=False)]
        else:
            missed = np.flatnonzero((labels == AI) & ((all_preds == REAL).sum(0) >= max(1, len(models) - 1)))
            caught = np.flatnonzero((labels == AI) & (all_preds != REAL).all(0))
            picks += [(i, "AI, missed by most") for i in rng.choice(missed, min(3, len(missed)), replace=False)]
            picks += [(i, "AI, caught by all") for i in rng.choice(caught, min(2, len(caught)), replace=False)]
        if not picks:
            continue
        fig, axes = plt.subplots(len(picks), len(models) + 1,
                                 figsize=(1.9 * (len(models) + 1), 1.95 * len(picks)), squeeze=False)
        for r, (i, tag) in enumerate(picks):
            img = np.asarray(Image.open(gc.abs_path(base["paths"][i])).convert("RGB")
                             .resize((224, 224), Image.BILINEAR)) / 255.0
            overlay(axes[r, 0], img, None)
            axes[r, 0].imshow(img)
            axes[r, 0].set_ylabel(tag, fontsize=8, color=INK)
            for c, m in enumerate(models, start=1):
                heat = gc.upsample(cam_maps(cams[m])[i:i + 1], 224)[0].numpy()
                pred = CLASSES[cams[m]["preds"][i]]
                overlay(axes[r, c], img, heat / max(heat.max(), 1e-12), f"pred: {pred}")
        for c, title in enumerate(["Input"] + [gc.MODEL_LABELS[m] for m in models]):
            axes[0, c].set_title(title, fontsize=9)
        fig.suptitle("Grad-CAM of the predicted class, " + ("test set" if split == "test" else "never-seen faces"),
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        save_fig(fig, args.out / f"examples_{split}.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. deletion  (RQ2: are the maps faithful?)
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def cmd_deletion(args) -> None:
    device = gc.get_device()
    curve_rows, auc_rows = [], []
    for name in args.models:
        cf = cams_file(args.cache, name, "test")
        if not cf.exists():
            print(f"[SKIP] {cf} not found (run  python explain.py compute).")
            continue
        cams = load_npz(cf)
        rows = stratified(cams["labels"], args.per_class, args.seed)
        model, size = gc.load_classifier(name, device)
        items = [(gc.abs_path(cams["paths"][i]), int(cams["labels"][i])) for i in rows]
        loader = gc.make_loader(items, size, args.batch_size, args.num_workers)

        maps = cam_maps(cams)[rows]
        sigma = float(gc.spread(gc.to_distribution(gc.upsample(maps, size))[0]).mean())
        blob = gc.centre_blob(size, sigma).to(device)
        target = torch.as_tensor(cams["preds"][rows])
        gen = torch.Generator().manual_seed(args.seed)

        orderings = ["Grad-CAM", "Centre blob", "Random"]
        prob_sum = {(o, f): 0.0 for o in orderings for f in DELETION_FRACTIONS}
        kept_sum = dict.fromkeys(prob_sum, 0.0)
        for images, _, idx in tqdm(loader, desc=f"  deletion {name:<12}", leave=False):
            images = images.to(device)
            b = len(idx)
            tgt = target[idx].to(device)
            blurred = gc.blur(images, args.blur_sigma)
            scores = {
                "Grad-CAM": gc.upsample(maps[idx.numpy()], size).to(device),
                "Centre blob": blob.expand(b, size, size),
                # random blobs at the same grid size as this model's maps
                "Random": gc.random_blobs(b, maps.shape[1], size, gen).to(device),
            }
            clean = None
            for o in orderings:
                for f in DELETION_FRACTIONS:
                    if f == 0 and clean is not None:
                        p, keep = clean
                    else:
                        x = gc.blur_fill(images, blurred, gc.top_fraction_mask(scores[o], f))
                        logits = model(x)
                        p = torch.softmax(logits, 1).gather(1, tgt.view(-1, 1)).squeeze(1)
                        keep = logits.argmax(1) == tgt
                        if f == 0:
                            clean = (p, keep)
                    prob_sum[(o, f)] += float(p.sum())
                    kept_sum[(o, f)] += float(keep.float().sum())
        n = len(items)
        for o in orderings:
            probs = [prob_sum[(o, f)] / n for f in DELETION_FRACTIONS]
            kept = [kept_sum[(o, f)] / n for f in DELETION_FRACTIONS]
            for f, p, k in zip(DELETION_FRACTIONS, probs, kept):
                curve_rows.append({"model": name, "ordering": o, "fraction_blurred": f,
                                   "mean_prob_original_class": p, "prediction_kept": k, "n": n})
            span = DELETION_FRACTIONS[-1] - DELETION_FRACTIONS[0]
            auc_rows.append({"model": name, "ordering": o, "n": n,
                             "deletion_auc": trapezoid(probs, DELETION_FRACTIONS) / span})
        print(f"  {name:<12} deletion AUC (lower = more faithful): " + ", ".join(
            f"{r['ordering']} {r['deletion_auc']:.3f}" for r in auc_rows if r["model"] == name))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_csv(curve_rows, args.out / "deletion.csv")
    write_csv(auc_rows, args.out / "deletion_auc.csv")
    _plot_deletion(curve_rows, args)


def _plot_deletion(rows, args) -> None:
    models = [m for m in args.models if any(r["model"] == m for r in rows)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 3.2), sharey=True, squeeze=False)
    styles = {"Grad-CAM": dict(linestyle="-", linewidth=2),
              "Centre blob": dict(color=BASELINE, linestyle="--", linewidth=1.5),
              "Random": dict(color=BASELINE, linestyle=":", linewidth=1.5)}
    for ax, name in zip(axes[0], models):
        ends = []
        for o, st in styles.items():
            pts = [(r["fraction_blurred"], r["mean_prob_original_class"]) for r in rows
                   if r["model"] == name and r["ordering"] == o]
            x, y = np.array(pts).T
            kw = dict(st)
            kw.setdefault("color", MODEL_COLOURS[name])
            ax.plot(x * 100, y, marker="o", markersize=3, label=o, **kw)
            ends.append([y[-1], o, x[-1] * 100])
        # Direct labels at the line ends, nudged apart so they never overlap.
        ends.sort(key=lambda e: e[0])
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.06)
        for y_end, o, x_end in ends:
            ax.text(x_end + 1.5, y_end, o, fontsize=7, color=INK2, va="center")
        ax.set_title(gc.MODEL_LABELS[name], loc="left")
        ax.set_xlabel("% of pixels blurred")
        ax.set_xlim(0, DELETION_FRACTIONS[-1] * 100 + 18)
        ax.set_ylim(0, 1.02)
        style(ax, "both")
    axes[0, 0].set_ylabel("Confidence in original prediction")
    handles = [Line2D([], [], color=INK2, **{k: v for k, v in s.items() if k != "color"}) for s in styles.values()]
    fig.legend(handles, list(styles), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("Deletion test: blurring the pixels Grad-CAM highlights should hurt most",
                 x=0.01, y=1.14, ha="left", fontsize=10)
    fig.tight_layout()
    save_fig(fig, args.out / "deletion.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. occlusion  (RQ2 cross-check without Grad-CAM)
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def cmd_occlusion(args) -> None:
    rf = regions_file(args.cache, "test")
    if not rf.exists():
        print(f"[SKIP] {rf} not found (run  python explain.py regions).")
        return
    regions = load_npz(rf)
    found = np.flatnonzero(regions["found"])
    rows = found[stratified(regions["labels"][found], args.per_class, args.seed)]
    items = [(gc.abs_path(regions["paths"][i]), int(regions["labels"][i])) for i in rows]
    regmaps_np = regions["maps"][rows]                  # uint8, (n, grid, grid)
    regmaps = torch.as_tensor(regmaps_np)
    labels = regions["labels"][rows]
    print(f"  {len(items)} test images with a detected face")
    device = gc.get_device()
    out_rows = []
    for name in args.models:
        model, size = gc.load_classifier(name, device)
        loader = gc.make_loader(items, size, args.batch_size, args.num_workers)
        gen = torch.Generator().manual_seed(args.seed)
        clean = np.zeros(len(items), bool)
        region_ok = np.zeros((len(REGIONS), len(items)), bool)
        control_ok = np.zeros_like(region_ok)
        for images, lab, idx in tqdm(loader, desc=f"  occlusion {name:<12}", leave=False):
            images, lab, ids = images.to(device), lab.to(device), idx.numpy()
            blurred = gc.blur(images, args.blur_sigma)
            R = F.interpolate(regmaps[idx].unsqueeze(1).float(), size=(size, size),
                              mode="nearest").squeeze(1).to(device)
            noise = gc.random_blobs(len(ids), 7, size, gen).to(device)
            clean[ids] = (model(images).argmax(1) == lab).cpu().numpy()
            for k in range(len(REGIONS)):
                mask = R == k
                region_ok[k, ids] = (model(gc.blur_fill(images, blurred, mask)).argmax(1) == lab).cpu().numpy()
                # Control: blur the same number of pixels, in random blobs.
                ctrl = gc.top_count_mask(noise, mask.flatten(1).sum(1))
                control_ok[k, ids] = (model(gc.blur_fill(images, blurred, ctrl)).argmax(1) == lab).cpu().numpy()
        for c, cls in enumerate(CLASSES):
            m = labels == c
            if not m.any():
                continue
            clean_acc = float(clean[m].mean())
            for k, region in enumerate(REGIONS):
                out_rows.append({
                    "model": name, "class": cls, "region": region, "n": int(m.sum()),
                    "region_area": float((regmaps_np[m] == k).mean()),
                    "clean_accuracy": clean_acc,
                    "accuracy": float(region_ok[k, m].mean()),
                    "drop_pp": (clean_acc - float(region_ok[k, m].mean())) * 100,
                    "control_accuracy": float(control_ok[k, m].mean()),
                    "control_drop_pp": (clean_acc - float(control_ok[k, m].mean())) * 100,
                })
        print(f"  {name:<12} clean {clean.mean():.3f} | blurred region (same-size random): " + "  ".join(
            f"{region} {region_ok[k].mean():.3f} ({control_ok[k].mean():.3f})"
            for k, region in enumerate(REGIONS)))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_csv(out_rows, args.out / "occlusion.csv")

    models = [m for m in args.models if any(r["model"] == m for r in out_rows)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(4.3 * len(CLASSES), 3.4), sharey=True, squeeze=False)
    for ax, cls in zip(axes[0], CLASSES):
        vals = np.zeros((len(models), len(REGIONS)))
        ctrl = np.zeros_like(vals)
        for r in out_rows:
            if r["class"] == cls and r["model"] in models:
                i, j = models.index(r["model"]), REGIONS.index(r["region"])
                vals[i, j], ctrl[i, j] = r["drop_pp"], r["control_drop_pp"]
        pos = grouped_bars(ax, REGIONS, [gc.MODEL_LABELS[m] for m in models], vals,
                           [MODEL_COLOURS[m] for m in models])
        ax.scatter(pos.ravel(), ctrl.ravel(), s=14, facecolor="white", edgecolor=INK,
                   linewidth=0.8, zorder=3)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.set_title(CLASS_LABELS[cls], loc="left")
        style(ax)
    axes[0, 0].set_ylabel("Accuracy drop when blurred (pp)")
    handles, labs = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                          markeredgecolor=INK, markersize=5))
    labs.append("Same-size random blur")
    fig.legend(handles, labs, loc="upper center", ncol=len(labs), bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("Occlusion: blur one face region and see how much each class's accuracy drops",
                 x=0.01, y=1.14, ha="left", fontsize=10)
    fig.tight_layout()
    save_fig(fig, args.out / "occlusion.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. robustness  (RQ3: do the maps survive realistic degradations?)
# ═══════════════════════════════════════════════════════════════════════════════

def _pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1) - a.reshape(len(a), -1).mean(1, keepdims=True)
    b = b.reshape(len(b), -1) - b.reshape(len(b), -1).mean(1, keepdims=True)
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(1) / den, np.nan)


def _top_iou(a: np.ndarray, b: np.ndarray, frac: float = 0.2, size: int = 56) -> np.ndarray:
    ma = gc.top_fraction_mask(gc.upsample(a, size), frac)
    mb = gc.top_fraction_mask(gc.upsample(b, size), frac)
    inter = (ma & mb).flatten(1).sum(1).float()
    union = (ma | mb).flatten(1).sum(1).float()
    return (inter / union.clamp_min(1)).numpy()


def cmd_robustness(args) -> None:
    from evaluate_robustness import DEGRADATIONS
    if not split_available("test"):
        return
    device = gc.get_device()
    items = gc.list_images("test", args.per_class, args.seed)
    labels = np.array([l for _, l in items])
    degs = list(DEGRADATIONS)
    assert degs[0] == "clean", "the clean condition must come first"
    out_rows = []
    for name in args.models:
        model, size = gc.load_classifier(name, device)
        cam = gc.GradCAM(model, name)
        loader = gc.make_loader(items, size, args.batch_size, args.num_workers,
                                dataset=gc.MultiViewDataset(items, size, DEGRADATIONS))
        maps, preds = None, np.zeros((len(degs), len(items)), np.int64)
        for views, _, idx in tqdm(loader, desc=f"  robustness {name:<12}", leave=False):
            ids, clean_pred = idx.numpy(), None
            for v in range(len(degs)):
                # Degraded images are explained for the class predicted on the
                # clean image, so the maps answer the same question.
                logits, m = cam(views[:, v].to(device), {"map": clean_pred})
                if maps is None:
                    maps = np.zeros((len(degs), len(items)) + m["map"].shape[1:], np.float32)
                maps[v, ids] = m["map"]
                p = logits.argmax(1)
                preds[v, ids] = p.cpu().numpy()
                if v == 0:
                    clean_pred = p
        for v, deg in enumerate(degs):
            out_rows.append({
                "model": name, "degradation": deg, "n": len(items),
                "accuracy": float((preds[v] == labels).mean()),
                "prediction_changed": float((preds[v] != preds[0]).mean()),
                "cam_pearson": float(np.nanmean(_pearson_rows(maps[0], maps[v]))),
                "cam_top20_iou": float(_top_iou(maps[0], maps[v]).mean()),
            })
            r = out_rows[-1]
            print(f"  {name:<12} {deg:<12} acc={r['accuracy']:.3f}  changed={r['prediction_changed']:.3f}  "
                  f"map r={r['cam_pearson']:.3f}  top20 IoU={r['cam_top20_iou']:.3f}")
        cam.remove()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_csv(out_rows, args.out / "robustness.csv")

    models = [m for m in args.models if any(r["model"] == m for r in out_rows)]
    if not models:
        return
    degs = list(DEGRADATIONS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), squeeze=False)
    for ax, key, ylabel, deg_list in (
        (axes[0, 0], "cam_pearson", "Map similarity to clean image (Pearson r)", degs[1:]),
        (axes[0, 1], "accuracy", "Accuracy", degs),
    ):
        vals = np.zeros((len(models), len(deg_list)))
        for r in out_rows:
            if r["degradation"] in deg_list and r["model"] in models:
                vals[models.index(r["model"]), deg_list.index(r["degradation"])] = r[key]
        grouped_bars(ax, deg_list, [gc.MODEL_LABELS[m] for m in models], vals,
                     [MODEL_COLOURS[m] for m in models])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", labelrotation=20)
        style(ax)
    handles, labs = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("Robustness: do the explanations stay put when the photo is compressed or downscaled?",
                 x=0.01, y=1.14, ha="left", fontsize=10)
    fig.tight_layout()
    save_fig(fig, args.out / "robustness.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. sanity  (maps must depend on the learned weights)
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_sanity(args) -> None:
    if not split_available("test"):
        return
    device = gc.get_device()
    items = gc.list_images("test", args.per_class, args.seed)
    stages = ["head", "head + top layers"]
    out_rows = []
    for name in args.models:
        trained, size = gc.load_classifier(name, device)
        loader = gc.make_loader(items, size, args.batch_size, args.num_workers)

        def run(model, targets=None):
            cam = gc.GradCAM(model, name)
            maps, preds = None, np.zeros(len(items), np.int64)
            for images, _, idx in tqdm(loader, desc=f"  sanity {name:<12}", leave=False):
                tgt = None if targets is None else torch.as_tensor(targets[idx.numpy()])
                logits, m = cam(images.to(device), {"map": tgt})
                if maps is None:
                    maps = np.zeros((len(items),) + m["map"].shape[1:], np.float32)
                maps[idx.numpy()] = m["map"]
                preds[idx.numpy()] = logits.argmax(1).cpu().numpy()
            cam.remove()
            return maps, preds

        base_maps, base_preds = run(trained)
        for k, stage in enumerate(stages):
            torch.manual_seed(args.seed)
            model = copy.deepcopy(trained)
            modules = [model.head] + (gc.last_block_modules(model, name) if k >= 1 else [])
            gc.reinitialise(modules)
            maps, _ = run(model.eval(), base_preds)
            rho = np.array([spearmanr(a.ravel(), b.ravel())[0]
                            if a.std() > 0 and b.std() > 0 else np.nan
                            for a, b in zip(base_maps, maps)])
            out_rows.append({"model": name, "randomised": stage, "n": len(items),
                             "spearman_mean": float(np.nanmean(rho)),
                             "spearman_sd": float(np.nanstd(rho)),
                             "undefined_rate": float(np.isnan(rho).mean())})
            print(f"  {name:<12} randomised {stage:<18} rank corr. with trained maps = "
                  f"{out_rows[-1]['spearman_mean']:.3f}")
            del model
        del trained
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_csv(out_rows, args.out / "sanity.csv")

    models = [m for m in args.models if any(r["model"] == m for r in out_rows)]
    if not models:
        return
    vals = np.zeros((len(models), len(stages)))
    for r in out_rows:
        vals[models.index(r["model"]), stages.index(r["randomised"])] = r["spearman_mean"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    grouped_bars(ax, [f"randomised: {s}" for s in stages], [gc.MODEL_LABELS[m] for m in models],
                 vals, [MODEL_COLOURS[m] for m in models])
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set_ylim(min(-0.2, vals.min() - 0.05), 1.0)
    ax.set_ylabel("Rank correlation with trained maps")
    style(ax)
    ax.legend(ncol=2, loc="upper right")
    ax.set_title("Sanity check: maps should change once learned weights are destroyed\n"
                 "(close to 0 = the map depends on what the model learned)", loc="left")
    save_fig(fig, args.out / "sanity.png")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_PER_CLASS = {"compute": 0, "regions": 0, "analyze": 0, "deletion": 200,
                     "occlusion": 0, "robustness": 150, "sanity": 100}


def cmd_all(args) -> None:
    requested = args.per_class
    for step, fn in (("compute", cmd_compute), ("regions", cmd_regions), ("analyze", cmd_analyze),
                     ("deletion", cmd_deletion), ("occlusion", cmd_occlusion),
                     ("robustness", cmd_robustness), ("sanity", cmd_sanity)):
        print(f"\n{'=' * 70}\n{step}\n{'=' * 70}")
        args.per_class = DEFAULT_PER_CLASS[step] if requested is None else requested
        fn(args)


def parse_args() -> argparse.Namespace:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--models", nargs="+", choices=gc.MODEL_NAMES, default=gc.MODEL_NAMES)
    common.add_argument("--splits", nargs="+", choices=gc.SPLITS, default=list(gc.SPLITS),
                        help="Image sets for compute / regions / analyze.")
    common.add_argument("--per_class", type=int, default=None,
                        help="Images per class. compute/regions/analyze/occlusion: 0 = all "
                             "(default). deletion/robustness/sanity: sample size "
                             "(defaults 200/150/100).")
    common.add_argument("--out", type=Path, default=Path(config.GRADCAM_RESULTS_DIR),
                        help="Figures and tables.")
    common.add_argument("--cache", type=Path, default=Path(config.GRADCAM_CACHE_DIR),
                        help="Saved maps and regions.")
    common.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    common.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    common.add_argument("--grid", type=int, default=112, help="Region / analysis grid size.")
    common.add_argument("--blur_sigma", type=float, default=8.0,
                        help="Gaussian blur (pixels at 224) used to remove image content.")
    common.add_argument("--seed", type=int, default=config.SEED)

    p = argparse.ArgumentParser(description="Grad-CAM experiments.",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("Usage")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn, help_text in (
        ("compute", cmd_compute, "1. Grad-CAM maps for all images and models (GPU)"),
        ("regions", cmd_regions, "2. face regions + edit-difference maps (CPU)"),
        ("analyze", cmd_analyze, "3. where the models look: figures + tables (CPU)"),
        ("deletion", cmd_deletion, "4. faithfulness: deletion curves (GPU)"),
        ("occlusion", cmd_occlusion, "5. faithfulness: region occlusion (GPU)"),
        ("robustness", cmd_robustness, "6. map stability under degradations (GPU)"),
        ("sanity", cmd_sanity, "7. model-randomisation sanity check (GPU)"),
        ("all", cmd_all, "run steps 1-7 in order"),
    ):
        sp = sub.add_parser(name, parents=[common], help=help_text)
        sp.set_defaults(func=fn, step=name)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.command != "all" and args.per_class is None:
        args.per_class = DEFAULT_PER_CLASS[args.command]
    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
