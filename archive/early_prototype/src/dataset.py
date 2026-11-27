"""Dataset handling for face biometric encryption.

Uses LFW (Labeled Faces in the Wild) as a default public face dataset.
If DFW or another dataset is available locally, this module can be
extended to support it.
"""

import os
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split


RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


@dataclass
class ImageSample:
    """Single face sample.

    Attributes
    ----------
    image_path: str
        Path to the (preprocessed) image on disk.
    identity: str
        Person ID / name.
    split: str
        One of {"train", "test"}.
    """

    image_path: str
    identity: str
    split: str


class FaceDatasetManager:
    """Manages loading and splitting a face dataset for biometric encryption.

    For academic reproducibility, we:
    - Use LFW via scikit-learn (aligned face images, multiple images/identity).
    - Produce explicit train/test splits at identity level.
    - Persist metadata so that other modules only see file paths + labels.
    """

    def __init__(self, raw_dir: str, processed_dir: str) -> None:
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

    def load_lfw(self, min_faces_per_person: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Download and load the LFW dataset.

        Parameters
        ----------
        min_faces_per_person: int
            Minimum number of images per identity to keep. Ensures
            multiple samples per subject for genuine trials.
        """

        lfw = fetch_lfw_people(
            data_home=self.raw_dir,
            min_faces_per_person=min_faces_per_person,
            color=True,
            resize=0.5,
            funneled=True,
            download_if_missing=True,
        )
        images = lfw.images  # shape: (N, H, W, 3)
        labels = lfw.target_names[lfw.target]
        return images, labels

    def train_test_split_by_identity(
        self,
        labels: np.ndarray,
        test_size: float = 0.3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Split subjects into train/test sets by identity.

        This avoids identity leakage between splits.
        """

        unique_ids = np.unique(labels)
        train_ids, test_ids = train_test_split(
            unique_ids,
            test_size=test_size,
            random_state=RANDOM_SEED,
            shuffle=True,
        )

        train_mask = np.isin(labels, train_ids)
        test_mask = np.isin(labels, test_ids)
        return train_mask, test_mask

    def build_metadata(
        self,
        processed_root: str,
    ) -> List[ImageSample]:
        """Scan `processed_root` and build metadata list.

        Expects structure: processed_root/identity_name/*.png
        The split (train/test) is inferred from directory naming or an
        external protocol. For simplicity, we store split in the
        filename (e.g. `*_train.png` / `*_test.png`).
        """

        samples: List[ImageSample] = []
        for identity in os.listdir(processed_root):
            id_dir = os.path.join(processed_root, identity)
            if not os.path.isdir(id_dir):
                continue
            for fname in os.listdir(id_dir):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                fpath = os.path.join(id_dir, fname)
                if "_train" in fname:
                    split = "train"
                elif "_test" in fname:
                    split = "test"
                else:
                    # default: treat as train
                    split = "train"
                samples.append(ImageSample(image_path=fpath, identity=identity, split=split))
        return samples

    def group_by_identity(self, samples: List[ImageSample]) -> Dict[str, List[ImageSample]]:
        groups: Dict[str, List[ImageSample]] = {}
        for s in samples:
            groups.setdefault(s.identity, []).append(s)
        return groups
