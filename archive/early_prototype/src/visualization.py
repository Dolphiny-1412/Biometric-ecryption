"""Visualization of encrypted binary templates as image-like outputs.

The goal is to convert binary templates (0/1 vectors) into noise-like
images that:
- Do not reveal interpretable face structure.
- Are still deterministic given the underlying binary template.
"""

import os
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from .encryption import EncryptedTemplate


def binary_to_image_array(binary: np.ndarray) -> np.ndarray:
    """Convert a 1D binary vector into a square-ish grayscale image.

    If the length is not a perfect square, we pad with zeros up to the
    next square.
    """

    length = binary.shape[0]
    side = int(np.ceil(np.sqrt(length)))
    padded_length = side * side
    padded = np.zeros(padded_length, dtype="uint8")
    padded[:length] = binary

    img = padded.reshape(side, side) * 255  # 0 -> 0, 1 -> 255
    return img.astype("uint8")


def save_encrypted_images(
    encrypted_templates: Dict[Tuple[str, int], EncryptedTemplate],
    out_dir: str,
) -> None:
    """Save encrypted templates as PNG images.

    Parameters
    ----------
    encrypted_templates: dict
        Mapping from (identity, index) -> EncryptedTemplate.
    out_dir: str
        Directory where encrypted images will be written.
    """

    os.makedirs(out_dir, exist_ok=True)

    for (identity, idx), tmpl in encrypted_templates.items():
        arr = binary_to_image_array(tmpl.binary_template)
        img = Image.fromarray(arr, mode="L")  # grayscale

        fname = f"{identity}_{idx}.png"
        out_path = os.path.join(out_dir, fname)
        img.save(out_path)
