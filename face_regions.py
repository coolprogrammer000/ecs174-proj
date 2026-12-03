"""
Face-region masks for the Grad-CAM region analysis, and edit-difference maps
for photoshopped images.

Face regions
────────────
OpenCV's YuNet face detector (Wu et al., 2023; ~230 KB ONNX model, downloaded
once to checkpoints/) returns a face box plus five landmarks: both eyes, the
nose tip and both mouth corners. From those we draw five regions on a small
square grid. The grid uses the same square frame the classifiers see (every
image is resized to a square before classification), so Grad-CAM maps and
region masks line up pixel for pixel.

    0 outside   hair, background, neck, clothes (outside the face oval)
    1 skin      the rest of the face oval (cheeks, forehead, chin)
    2 eyes      both eyes and eyebrows
    3 nose      nose bridge and tip
    4 mouth     lips and mouth corners
  255           no face found: the image is left out of region statistics

The regions are ellipses placed relative to the landmarks, which is accurate
enough for Grad-CAM maps that are only 7x7 or 14x14 cells to begin with.

Edit-difference maps
────────────────────
Every photoshopped test image comes from a CelebHQ-FM person folder that also
holds <id>_none.jpg: the same face re-rendered by the editing pipeline with no
edit applied. |edited - none| therefore shows where the edit changed the
image. The edits re-render the whole face, so the maps also pick up hair
texture everywhere; treat them as a rough guide to the edit location, not as
exact ground truth.
"""
from __future__ import annotations

import re
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

import config

REGIONS = ["outside", "skin", "eyes", "nose", "mouth"]
NO_FACE = 255

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_PATH = Path(config.CHECKPOINT_DIR) / "face_detection_yunet_2023mar.onnx"
DETECT_SIZE = 320          # images are squashed to this square before detection
_SHIFT = 4                 # cv2 drawing sub-pixel precision (1/16 px)


def ensure_detector(path: Path = YUNET_PATH) -> Path:
    """Download the YuNet model on first use."""
    if path.exists() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the YuNet face detector -> {path}")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(YUNET_URL, tmp)
    if tmp.stat().st_size < 100_000:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"The YuNet download looks wrong. Download it manually from\n  {YUNET_URL}\n"
            f"and save it as  {path}"
        )
    tmp.replace(path)
    return path


def read_square(path: Path, size: int) -> np.ndarray:
    """Read an image (BGR) and squash it to size x size, like the classifiers do."""
    data = np.fromfile(str(path), dtype=np.uint8)       # works with non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


class FaceRegionMapper:
    """Image -> (region map on a grid x grid square, face row or None)."""

    def __init__(self, grid: int = 112, score_threshold: float = 0.6):
        self.grid = grid
        self.detector = cv2.FaceDetectorYN.create(
            str(ensure_detector()), "", (DETECT_SIZE, DETECT_SIZE),
            score_threshold, 0.3, 50,
        )

    def detect(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        """bgr: DETECT_SIZE x DETECT_SIZE image. Returns the most confident face:
        [x, y, w, h, 5 x (landmark x, y), score] in DETECT_SIZE pixels."""
        _, faces = self.detector.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        return faces[int(np.argmax(faces[:, -1]))]

    def regions(self, face: Optional[np.ndarray]) -> np.ndarray:
        g = self.grid
        if face is None:
            return np.full((g, g), NO_FACE, np.uint8)

        s = g / DETECT_SIZE
        x, y, w, h = (face[:4] * s).tolist()
        eye_a, eye_b, nose, mouth_a, mouth_b = (face[4:14].reshape(5, 2) * s)

        d = max(float(np.linalg.norm(eye_b - eye_a)), 1.0)          # inter-ocular distance
        roll = float(np.degrees(np.arctan2(eye_b[1] - eye_a[1], eye_b[0] - eye_a[0])))
        eye_mid = (eye_a + eye_b) / 2
        mouth_mid = (mouth_a + mouth_b) / 2
        down = mouth_mid - eye_mid
        down = down / max(float(np.linalg.norm(down)), 1e-6)         # face's own "down"

        canvas = np.zeros((g, g), np.uint8)

        def ellipse(centre, half_w, half_h, value, angle=roll):
            k = 1 << _SHIFT
            cv2.ellipse(
                canvas,
                (int(round(centre[0] * k)), int(round(centre[1] * k))),
                (max(1, int(round(half_w * k))), max(1, int(round(half_h * k)))),
                angle, 0, 360, int(value), thickness=-1, lineType=cv2.LINE_8, shift=_SHIFT,
            )

        # Face oval: the detector box, stretched up a little to cover the forehead.
        ellipse((x + w / 2, y + h * 0.45), w * 0.5, h * 0.58, 1, angle=0)
        # Eyes + eyebrows.
        for eye in (eye_a, eye_b):
            ellipse(eye - down * 0.16 * d, 0.36 * d, 0.31 * d, 2)
        # Nose: from the bridge between the eyes to just below the tip.
        top = eye_mid + down * 0.08 * d
        bottom = nose + down * 0.12 * d
        ellipse((top + bottom) / 2, 0.19 * d, max(float(np.linalg.norm(bottom - top)) / 2, 1.0), 3)
        # Mouth.
        mouth_w = float(np.linalg.norm(mouth_b - mouth_a))
        ellipse(mouth_mid + down * 0.04 * d, 0.62 * mouth_w, 0.25 * d, 4)
        return canvas

    def __call__(self, path: Path) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Returns (region map, face row or None, the image squashed to the grid as RGB)."""
        bgr = read_square(path, DETECT_SIZE)
        face = self.detect(bgr)
        small = cv2.resize(bgr, (self.grid, self.grid), interpolation=cv2.INTER_AREA)
        return self.regions(face), face, small[:, :, ::-1]


# ── Photoshopped edits ────────────────────────────────────────────────────────

def parse_edit(processed_path: Path) -> Tuple[str, str]:
    """'1000_smile_high.jpg' -> ('1000', 'smile_high'); 'flickr_0500.png' -> ('flickr', '0500')."""
    pid, _, edit = Path(processed_path).stem.partition("_")
    return pid, edit


def find_unedited(processed_path: Path) -> Tuple[Optional[Path], str]:
    """Locate <id>_none.jpg for a processed photoshopped image.
    Returns (path or None, edit type)."""
    pid, edit = parse_edit(processed_path)
    root = Path(config.RAW_DIR) / "photoshopped"
    for part in ("train", "test"):
        none = root / part / pid / f"{pid}_none.jpg"
        if none.exists():
            # prepare_data_local.py appends _<n> only on a filename clash; strip it
            # if the raw folder has no file under the longer name.
            if not (root / part / pid / Path(processed_path).name).exists():
                edit = re.sub(r"_\d+$", "", edit)
            return none, edit
    return None, edit


def edit_difference(edited: Path, unedited: Path, grid: int) -> np.ndarray:
    """Mean absolute RGB difference between edited and unedited image on a
    grid x grid square, lightly smoothed. Larger = changed more by the edit."""
    a = read_square(edited, grid).astype(np.float32)
    b = read_square(unedited, grid).astype(np.float32)
    diff = np.abs(a - b).mean(axis=2)
    return cv2.GaussianBlur(diff, (0, 0), sigmaX=1.5)
