"""
Shared pieces for the Grad-CAM experiments in explain.py.

  load_classifier()   load a trained backbone from checkpoints/
  GradCAM             batched Grad-CAM for all four backbones (CNNs and ViTs);
                      returns raw maps at the layer's own resolution
                      (7x7 for EfficientNet/ResNet, 14x14 for DeiT/ViT)
  list_images()       deterministic image lists for the test and cross-dataset sets
  ImageDataset        eval-time preprocessing (same as evaluate.py), with an
                      optional degradation for the robustness experiment
  map helpers         upsampling, normalisation, centre-blob baseline,
                      top-k masks and the blur perturbation
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import albumentations as A
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import gaussian_blur

import config
from dataset import IMG_EXTENSIONS
from models.deit import DeiTSmallClassifier
from models.efficientnet import EfficientNetClassifier
from models.resnet import ResNetClassifier
from models.vit import ViTBaseClassifier

MODELS = {
    "efficientnet": (EfficientNetClassifier, config.EFFICIENTNET_SIZE),
    "resnet":       (ResNetClassifier,       config.RESNET_SIZE),
    "deit":         (DeiTSmallClassifier,    config.DEIT_SIZE),
    "vit":          (ViTBaseClassifier,      config.VIT_SIZE),
}
MODEL_NAMES = list(MODELS)
MODEL_LABELS = {
    "efficientnet": "EfficientNet-B0",
    "resnet":       "ResNet-50",
    "deit":         "DeiT-Small",
    "vit":          "ViT-Base",
}

SPLITS = ("test", "cross_eval")
SPLIT_CLASSES = {
    "test":       list(config.CLASSES),          # real, photoshopped, ai_generated
    "cross_eval": ["real", "ai_generated"],      # binary, never-seen sources
}

_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Models ────────────────────────────────────────────────────────────────────

def load_classifier(name: str, device: torch.device) -> Tuple[nn.Module, int]:
    """Load checkpoints/<name>_best.pth. Returns (model in eval mode, input size)."""
    cls, size = MODELS[name]
    ckpt = Path(config.CHECKPOINT_DIR) / f"{name}_best.pth"
    if not ckpt.exists():
        script = "train_cnn.py" if name in ("efficientnet", "resnet") else "train_transformer.py"
        raise FileNotFoundError(
            f"No checkpoint at {ckpt}. Train the model first:  python {script} --model {name}"
        )
    model = cls(num_classes=config.NUM_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.to(device).eval(), size


def target_layer(model: nn.Module, name: str) -> nn.Module:
    """The layer Grad-CAM reads activations and gradients from."""
    bb = model.backbone
    if name == "efficientnet":
        return bb.bn2            # last conv feature map (1280 x 7 x 7), feeds global pooling
    if name == "resnet":
        return bb.layer4         # last stage (2048 x 7 x 7), feeds global pooling
    if name in ("deit", "vit"):
        # The head reads only the CLS token, so patch tokens leaving the last
        # block receive no gradient. Use the tokens entering the last block
        # (the output of the second-to-last block). The often-used
        # blocks[-1].norm1 gives all-zero maps for most images with our ViT-Base.
        return bb.blocks[-2]
    raise ValueError(f"Unknown model: {name}")


def last_block_modules(model: nn.Module, name: str) -> List[nn.Module]:
    """Modules re-initialised in the second stage of the sanity check: the top
    of the network down to (and including) the layer Grad-CAM reads."""
    bb = model.backbone
    if name == "efficientnet":
        return [bb.blocks[-1], bb.conv_head, bb.bn2]
    if name == "resnet":
        return [bb.layer4[-1]]
    if name in ("deit", "vit"):
        mods = [bb.blocks[-2], bb.blocks[-1], bb.norm]
        if isinstance(getattr(bb, "fc_norm", None), nn.Module):
            mods.append(bb.fc_norm)
        return mods
    raise ValueError(f"Unknown model: {name}")


def reinitialise(modules: Sequence[nn.Module]) -> None:
    """Replace learned weights with fresh random initialisation."""
    for module in modules:
        for m in module.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()


# ── Grad-CAM ──────────────────────────────────────────────────────────────────

class GradCAM:
    """Grad-CAM (Selvaraju et al., 2017), batched, for CNNs and ViTs.

    map = ReLU( sum_k  w_k * A_k ),   w_k = mean over positions of d(score)/d(A_k)

    Maps are returned at the target layer's resolution, ReLU applied but not
    normalised, so each analysis chooses its own normalisation and upsampling.
    """

    def __init__(self, model: nn.Module, name: str):
        self.model = model
        self.prefix = model.backbone.num_prefix_tokens if name in ("deit", "vit") else None
        self._acts: Optional[torch.Tensor] = None
        self._hook = target_layer(model, name).register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self._acts = output

    def _grid(self, t: torch.Tensor) -> torch.Tensor:
        """(B, C, h, w) for CNNs; ViT tokens (B, 1+h*w, C) -> (B, C, h, w)."""
        if self.prefix is None:
            return t
        t = t[:, self.prefix:, :]
        b, n, c = t.shape
        side = int(round(math.sqrt(n)))
        return t.transpose(1, 2).reshape(b, c, side, side)

    def __call__(
        self,
        images: torch.Tensor,
        targets: Dict[str, Optional[torch.Tensor]],
    ) -> Tuple[torch.Tensor, Dict[str, np.ndarray]]:
        """
        images:  (B, 3, H, W) on the model's device.
        targets: name -> (B,) class indices to explain; None = predicted class.
        Returns (logits, {name: maps (B, h, w) float32}).
        """
        maps: Dict[str, np.ndarray] = {}
        with torch.enable_grad():
            logits = self.model(images)
            acts = self._acts
            preds = logits.argmax(1)
            for key, tgt in targets.items():
                tgt = preds if tgt is None else tgt.to(logits.device)
                score = logits.gather(1, tgt.view(-1, 1)).sum()
                (grads,) = torch.autograd.grad(score, acts, retain_graph=True)
                a, g = self._grid(acts.detach()), self._grid(grads)
                weights = g.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * a).sum(dim=1))
                maps[key] = cam.float().cpu().numpy()
        self._acts = None
        return logits.detach(), maps

    def remove(self) -> None:
        self._hook.remove()


# ── Images ────────────────────────────────────────────────────────────────────

def split_root(split: str) -> Path:
    if split == "test":
        return Path(config.PROCESSED_DIR) / "test"
    if split == "cross_eval":
        return Path(config.CROSS_EVAL_DIR)
    raise ValueError(f"Unknown split: {split}")


def list_images(split: str, per_class: int = 0, seed: int = config.SEED) -> List[Tuple[Path, int]]:
    """Sorted (path, class index) pairs; per_class > 0 takes a fixed random subset per class."""
    root = split_root(split)
    rng = np.random.default_rng(seed)
    items: List[Tuple[Path, int]] = []
    for cls in SPLIT_CLASSES[split]:
        d = root / cls
        if not d.exists():
            hint = "prepare_data_local.py" if split == "test" else "prepare_data_cross.py"
            raise FileNotFoundError(f"Missing {d}. Run  python {hint}  first.")
        paths = sorted({p for ext in IMG_EXTENSIONS for p in d.glob(ext)})
        if per_class and len(paths) > per_class:
            keep = np.sort(rng.choice(len(paths), per_class, replace=False))
            paths = [paths[i] for i in keep]
        items.extend((p, config.CLASS_TO_IDX[cls]) for p in paths)
    return items


def rel_path(p: Path) -> str:
    """Path relative to the project root, with forward slashes (used as a join key)."""
    p = Path(p).resolve()
    try:
        return p.relative_to(Path(config.ROOT).resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def abs_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else Path(config.ROOT) / p


class ImageDataset(Dataset):
    """Resize + ImageNet normalisation, exactly as at evaluation time."""

    def __init__(self, items: Sequence[Tuple[Path, int]], image_size: int,
                 degrade: Optional[Callable[[Image.Image], Image.Image]] = None):
        self.items = list(items)
        self.degrade = degrade
        self.transform = A.Compose([
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=_MEAN, std=_STD),
            ToTensorV2(),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.degrade is not None:
            img = self.degrade(img)
        return self.transform(image=np.asarray(img))["image"], label, i


class MultiViewDataset(ImageDataset):
    """Returns every degradation of an image at once: (n_views, 3, H, W).
    One loader then serves all conditions of the robustness experiment."""

    def __init__(self, items, image_size, degrades: Dict[str, Callable]):
        super().__init__(items, image_size)
        self.degrades = list(degrades.values())

    def __getitem__(self, i: int):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        views = [self.transform(image=np.asarray(fn(img)))["image"] for fn in self.degrades]
        return torch.stack(views), label, i


def make_loader(items, image_size, batch_size, num_workers, degrade=None,
                dataset: Optional[Dataset] = None) -> DataLoader:
    # persistent_workers: re-iterating the same loader (several passes in one
    # experiment) reuses its worker processes, which are slow to start on Windows.
    return DataLoader(
        dataset if dataset is not None else ImageDataset(items, image_size, degrade),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def denormalise(images: torch.Tensor) -> np.ndarray:
    """(B,3,H,W) normalised tensor -> (B,H,W,3) floats in [0,1] for plotting."""
    mean = torch.tensor(_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()


# ── Map helpers ───────────────────────────────────────────────────────────────

def upsample(maps, size: int) -> torch.Tensor:
    """(N, h, w) maps -> (N, size, size) float32 tensor, bilinear."""
    t = torch.as_tensor(np.asarray(maps, dtype=np.float32) if not torch.is_tensor(maps) else maps)
    t = t.float().unsqueeze(1)
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False).squeeze(1)


def to_distribution(maps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalise each map to sum to 1. All-zero maps (nothing positive) become
    uniform. Returns (distributions, empty_mask)."""
    m = maps.clamp_min(0)
    total = m.flatten(1).sum(1)
    empty = total <= 0
    m = torch.where(empty.view(-1, 1, 1), torch.ones_like(m), m)
    return m / m.flatten(1).sum(1).view(-1, 1, 1), empty


def spread(dist: torch.Tensor) -> torch.Tensor:
    """RMS radius (in pixels, per axis) of each distribution around its own
    centre of mass. Used to size the centre-blob baseline."""
    n, h, w = dist.shape
    ys = torch.arange(h, dtype=dist.dtype).view(1, h, 1)
    xs = torch.arange(w, dtype=dist.dtype).view(1, 1, w)
    cy = (dist * ys).sum((1, 2)).view(-1, 1, 1)
    cx = (dist * xs).sum((1, 2)).view(-1, 1, 1)
    var = (dist * ((ys - cy) ** 2 + (xs - cx) ** 2)).sum((1, 2)) / 2
    return var.sqrt()


def centre_blob(size: int, sigma: float) -> torch.Tensor:
    """Isotropic Gaussian centred on the image, summing to 1: what a map would
    look like if the model only ever looked at the middle of the picture."""
    c = (size - 1) / 2
    ax = torch.arange(size, dtype=torch.float32) - c
    g = torch.exp(-(ax.view(-1, 1) ** 2 + ax.view(1, -1) ** 2) / (2 * max(sigma, 1e-3) ** 2))
    return g / g.sum()


def top_fraction_mask(scores: torch.Tensor, fraction: float) -> torch.Tensor:
    """(B, H, W) scores -> bool mask selecting the top `fraction` pixels per image."""
    flat = scores.flatten(1)
    n = int(round(fraction * flat.shape[1]))
    mask = torch.zeros_like(flat, dtype=torch.bool)
    if n > 0:
        mask.scatter_(1, flat.topk(n, dim=1).indices, True)
    return mask.view_as(scores)


def top_count_mask(scores: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Like top_fraction_mask, but with a per-image pixel count: (B,H,W), (B,) -> bool."""
    flat = scores.flatten(1)
    order = flat.argsort(dim=1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(flat.shape[1], device=flat.device).expand_as(order))
    return (ranks < counts.view(-1, 1).to(flat.device)).view_as(scores)


def random_blobs(batch: int, grid: int, size: int, generator: torch.Generator) -> torch.Tensor:
    """Smooth random score maps (random grid x grid noise, upsampled), so that
    'random' baselines remove blob-shaped areas like Grad-CAM does."""
    return upsample(torch.rand(batch, grid, grid, generator=generator), size)


def blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    k = 2 * int(math.ceil(3 * sigma)) + 1
    return gaussian_blur(images, kernel_size=[k, k], sigma=[sigma, sigma])


def blur_fill(images: torch.Tensor, blurred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Replace the masked pixels with a heavily blurred copy of the image.
    Blurring (rather than painting grey or black) removes the fine detail a
    fake detector relies on while keeping colours and layout, so the result
    stays close to a natural image."""
    m = mask.unsqueeze(1).to(images.dtype)
    return images * (1 - m) + blurred * m
