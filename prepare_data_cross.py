"""
Prepare the cross-dataset evaluation set.

Two sources, both copied into data/cross_eval/:

  ai_generated/  ← Kaggle "AI Face Dataset 3000 Images" (shavaizbutt)
                   https://www.kaggle.com/datasets/shavaizbutt/ai-face-dataset-3000-images

  real/          ← Kaggle "CelebA-HQ resized 256x256" (badasstechie)
                   https://www.kaggle.com/datasets/badasstechie/celebahq-resized-256x256
                   A flat folder of ~30k portrait images. Different provenance
                   from data/raw/ai_generated/real_vs_fake (the training real
                   pool), so this is a true cross-dataset on the real side.

Re-run safety
─────────────
Skips the (slow) Kaggle downloads if the destination subfolder already has
images. Pass --force to redownload both. Pass --src_ai / --src_real to point
at manually-extracted folders (skips kagglehub for that side).

Usage
─────
    pip install kagglehub
    python prepare_data_cross.py                              # auto-download both
    python prepare_data_cross.py --src_ai /path/to/ai         # manual AI source
    python prepare_data_cross.py --src_real /path/to/celeba   # manual real source
    python prepare_data_cross.py --n_real 1500                # cap real count
    python prepare_data_cross.py --force                      # force re-download

After running:
    python evaluate_cross_dataset.py --backbone resnet
"""

import argparse
import random
import shutil
from pathlib import Path
from typing import List, Optional

import config

KAGGLE_AI_HANDLE   = "shavaizbutt/ai-face-dataset-3000-images"
KAGGLE_REAL_HANDLE = "badasstechie/celebahq-resized-256x256"

DEST_ROOT = Path(config.DATA_ROOT) / "cross_eval"
AI_DEST   = DEST_ROOT / "ai_generated"
REAL_DEST = DEST_ROOT / "real"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def _collect(root: Path) -> List[Path]:
    # Sorted so the seeded sample is the same on every operating system
    # (and identical to the one the published results used).
    return sorted((p for p in root.rglob("*") if _is_image(p)),
                  key=lambda p: p.relative_to(root).as_posix().upper())


def _existing_image_count(d: Path) -> int:
    if not d.exists():
        return 0
    return sum(1 for p in d.iterdir() if _is_image(p))


def _kagglehub_download(handle: str) -> Path:
    try:
        import kagglehub
    except ImportError:
        raise SystemExit(
            "kagglehub not installed. Either:\n"
            "  pip install kagglehub\n"
            "or download the dataset manually and pass --src_ai/--src_real <path>."
        )
    print(f"  Downloading {handle} via kagglehub …")
    path = kagglehub.dataset_download(handle)
    print(f"  → {path}")
    return Path(path)


def _copy_with_unique_names(paths: List[Path], dest: Path, src_root: Path) -> None:
    """Copy every path into dest, prefixing with the parent folder name to
    avoid collisions when sources are nested under multiple subdirs."""
    for p in paths:
        if p.parent == src_root:
            fname = p.name
        else:
            fname = f"{p.parent.name}_{p.name}"
        out = dest / fname
        if out.exists():
            out = dest / f"{p.stem}_{hash(str(p)) & 0xFFFF}{p.suffix}"
        shutil.copy2(p, out)


# ── AI side ──────────────────────────────────────────────────────────────────

def prepare_ai(src: Optional[Path], force: bool) -> int:
    existing = _existing_image_count(AI_DEST)
    if existing > 0 and not force:
        print(f"  [skip] {AI_DEST} already has {existing} images. "
              f"Pass --force to re-download.")
        return existing

    src_path = Path(src) if src else _kagglehub_download(KAGGLE_AI_HANDLE)
    if not src_path.exists():
        raise SystemExit(f"Source path does not exist: {src_path}")

    paths = _collect(src_path)
    if not paths:
        raise SystemExit(f"No images found under {src_path}.")
    print(f"  Found {len(paths)} AI images to copy")

    if AI_DEST.exists():
        shutil.rmtree(AI_DEST)
    AI_DEST.mkdir(parents=True, exist_ok=True)
    _copy_with_unique_names(paths, AI_DEST, src_path)
    print(f"  Copied {len(paths)} → {AI_DEST}")
    return len(paths)


# ── Real side (CelebA-HQ — flat folder) ─────────────────────────────────────

def prepare_real(src: Optional[Path], n_real_arg: int, force: bool,
                 rng: random.Random) -> int:
    existing = _existing_image_count(REAL_DEST)
    if existing > 0 and not force:
        print(f"  [skip] {REAL_DEST} already has {existing} images. "
              f"Pass --force to re-download.")
        return existing

    src_path = Path(src) if src else _kagglehub_download(KAGGLE_REAL_HANDLE)
    if not src_path.exists():
        raise SystemExit(f"Source path does not exist: {src_path}")

    candidates = _collect(src_path)
    if not candidates:
        raise SystemExit(f"No images found under {src_path}.")

    rng.shuffle(candidates)

    # Default n_real: match the AI side for a balanced binary cross-eval set
    if n_real_arg > 0:
        n_real = min(n_real_arg, len(candidates))
    else:
        ai_count = _existing_image_count(AI_DEST)
        n_real = min(len(candidates), ai_count) if ai_count > 0 else len(candidates)

    chosen = candidates[:n_real]
    print(f"  Real pool: {len(candidates)} | sampling {len(chosen)}")

    if REAL_DEST.exists():
        shutil.rmtree(REAL_DEST)
    REAL_DEST.mkdir(parents=True, exist_ok=True)
    _copy_with_unique_names(chosen, REAL_DEST, src_path)
    print(f"  Copied {len(chosen)} → {REAL_DEST}")
    return len(chosen)


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare AI + real cross-evaluation dataset (both from Kaggle)."
    )
    p.add_argument("--src_ai", type=Path, default=None,
                   help="Path to manually-extracted shavaizbutt AI dataset.")
    p.add_argument("--src_real", type=Path, default=None,
                   help="Path to manually-extracted CelebA-HQ folder.")
    p.add_argument("--n_real", type=int, default=0,
                   help="Number of real images to copy. 0 = match AI count.")
    p.add_argument("--force", action="store_true",
                   help="Re-download even if destination folders already populated.")
    p.add_argument("--seed", type=int, default=config.SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    DEST_ROOT.mkdir(parents=True, exist_ok=True)

    print("Preparing AI side …")
    n_ai = prepare_ai(args.src_ai, args.force)

    print("\nPreparing real side …")
    n_real = prepare_real(args.src_real, args.n_real, args.force, rng)

    print(f"\nDone — cross-eval set ready at {DEST_ROOT}")
    print(f"  ai_generated: {n_ai}")
    print(f"  real:         {n_real}")
    print("\nNext:  python evaluate_cross_dataset.py --backbone resnet")


if __name__ == "__main__":
    main()
