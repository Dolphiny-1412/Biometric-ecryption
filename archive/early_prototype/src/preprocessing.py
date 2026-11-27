"""Preprocessing stage: detection, alignment, resizing, normalization.

This module takes images from the raw dataset (e.g., LFW arrays) and
writes aligned face crops to `data/processed/`.

For generality, we support MTCNN (via facenet-pytorch) for detection,
with a graceful fallback to simple center-cropping when detectors fail
or are unavailable.
"""

import os
from typing import Iterable, List, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    from facenet_pytorch import MTCNN

    _HAS_MTCNN = True
except Exception:  # pragma: no cover - optional dependency at runtime
    MTCNN = None
    _HAS_MTCNN = False


TARGET_SIZE = (128, 128)


def _init_mtcnn(device: str = "cpu"):
    if not _HAS_MTCNN:
        return None
    return MTCNN(image_size=TARGET_SIZE[0], margin=20, keep_all=False, post_process=True, device=device)


def detect_and_align_faces(
    images: np.ndarray,
    labels: np.ndarray,
    processed_dir: str,
    train_mask: np.ndarray,
    device: str = "cpu",
) -> List[Tuple[str, str]]:
    """Detects/aligned faces and saves them to disk.

    Parameters
    ----------
    images: np.ndarray
        Array of raw images (N, H, W, 3).
    labels: np.ndarray
        String labels (identities) of length N.
    processed_dir: str
        Root directory to store processed images.
    train_mask: np.ndarray
        Boolean mask indicating which indices belong to the train set.
    device: str
        Torch device string for MTCNN.

    Returns
    -------
    List of (image_path, split) tuples for all successfully processed images.
    """

    os.makedirs(processed_dir, exist_ok=True)
    mtcnn = _init_mtcnn(device=device)

    saved: List[Tuple[str, str]] = []

    for idx, (img, identity) in enumerate(zip(images, labels)):
        split = "train" if bool(train_mask[idx]) else "test"
        id_dir = os.path.join(processed_dir, str(identity))
        os.makedirs(id_dir, exist_ok=True)

        fname = f"{identity}_{idx}_{split}.png"
        out_path = os.path.join(id_dir, fname)

        # Convert numpy image to PIL
        pil_img = Image.fromarray(np.uint8(img))

        aligned = None
        if mtcnn is not None:
            try:
                # MTCNN returns a tensor or None
                face = mtcnn(pil_img)
                if face is not None:
                    # convert back to HWC uint8 for saving via OpenCV/PIL
                    face_np = face.permute(1, 2, 0).detach().cpu().numpy()
                    face_np = np.clip(face_np * 255.0, 0, 255).astype("uint8")
                    aligned = face_np
            except Exception:
                aligned = None

        if aligned is None:
            # Fallback: simple center crop + resize (LFW is already centered)
            np_img = np.array(pil_img)
            h, w = np_img.shape[:2]
            side = min(h, w)
            cy, cx = h // 2, w // 2
            half = side // 2
            crop = np_img[cy - half : cy + half, cx - half : cx + half]
            aligned = cv2.resize(crop, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        else:
            aligned = cv2.resize(aligned, TARGET_SIZE, interpolation=cv2.INTER_AREA)

        # Normalize to [0, 255] uint8 and save
        aligned = np.clip(aligned, 0, 255).astype("uint8")
        cv2.imwrite(out_path, cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR))
        saved.append((out_path, split))

    return saved


def load_processed_image(path: str) -> np.ndarray:
    """Load a processed image and normalize to [0, 1] float32 for the encoder."""

    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    img = img.astype("float32") / 255.0
    return img
