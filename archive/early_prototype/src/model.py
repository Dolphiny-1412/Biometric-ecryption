"""Face encoder model for feature-space template generation.

This module wraps a pretrained face recognition network and exposes a
simple interface that maps 128×128 RGB faces to a fixed-length
embedding vector (e.g. 512D), suitable for biometric encryption.

We use `facenet-pytorch`'s InceptionResnetV1 model as a robust,
academically-standard baseline.
"""

import os
from typing import List

import numpy as np
import torch
import torch.nn as nn
from facenet_pytorch import InceptionResnetV1


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class FaceEncoder(nn.Module):
    def __init__(self, pretrained: str = "vggface2", embedding_size: int = 512) -> None:
        super().__init__()
        self.backbone = InceptionResnetV1(pretrained=pretrained).eval()
        # InceptionResnetV1 already outputs 512D embeddings; the
        # `embedding_size` argument is kept for future extensibility.

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute embeddings for a batch of faces.

        Parameters
        ----------
        x: torch.Tensor
            Float tensor of shape (B, 3, H, W) with values in [0, 1].
        """

        return self.backbone(x)


def load_encoder(model_dir: str) -> FaceEncoder:
    """Instantiate the face encoder and (optionally) persist its weights.

    For simplicity, we load a pretrained model from facenet-pytorch and
    also save its state dict under `models/face_encoder.pth` for
    reproducibility.
    """

    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "face_encoder.pth")

    encoder = FaceEncoder().to(DEVICE)

    # Save the pretrained weights once so they are explicitly available
    # as a model artifact on disk.
    if not os.path.exists(model_path):
        torch.save(encoder.state_dict(), model_path)

    return encoder


@torch.no_grad()
def compute_embeddings(
    encoder: FaceEncoder,
    image_paths: List[str],
    batch_size: int = 32,
) -> np.ndarray:
    """Compute embeddings for a list of preprocessed images.

    Parameters
    ----------
    encoder: FaceEncoder
        Loaded encoder model.
    image_paths: List[str]
        Paths to preprocessed face images (RGB, 128×128).
    batch_size: int
        Batch size for efficient GPU/CPU usage.

    Returns
    -------
    np.ndarray
        Embeddings of shape (N, D).
    """

    from .preprocessing import load_processed_image

    encoder.eval()

    all_embs: List[np.ndarray] = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        imgs = []
        for p in batch_paths:
            img = load_processed_image(p)  # HWC, [0, 1]
            img = np.transpose(img, (2, 0, 1))  # CHW
            imgs.append(img)

        x = torch.from_numpy(np.stack(imgs)).float().to(DEVICE)
        embs = encoder(x).cpu().numpy()
        all_embs.append(embs)

    return np.concatenate(all_embs, axis=0)
