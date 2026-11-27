"""
Dataset handling module for LFW (Labeled Faces in the Wild) dataset.
Downloads, preprocesses, and provides PyTorch DataLoader.
"""

import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
import cv2
from typing import Tuple, Optional, List, Dict, Iterable


class LFWDataset(Dataset):
    """PyTorch Dataset for LFW face images."""
    
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform: Optional[callable] = None):
        """
        Args:
            images: Array of face images (N, H, W)
            labels: Array of person IDs (N,)
            transform: Optional transform to apply to images
        """
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = self.images[idx]
        label = int(self.labels[idx])
        
        # Convert to tensor and add channel dimension if needed
        if len(image.shape) == 2:
            image = torch.FloatTensor(image).unsqueeze(0)  # (1, H, W)
        else:
            image = torch.FloatTensor(image)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def download_lfw_dataset(min_faces_per_person: int = 20, data_dir: str = "data") -> Tuple[np.ndarray, np.ndarray, list]:
    """
    Download LFW dataset using sklearn.
    
    Args:
        min_faces_per_person: Minimum number of faces per person to include
        data_dir: Directory to store dataset
        
    Returns:
        images: Array of face images (N, H, W)
        labels: Array of person IDs (N,)
        target_names: List of person names
    """
    print("Downloading LFW dataset...")
    print("This may take a few minutes on first run...")
    
    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)
    
    # Fetch LFW dataset
    lfw_people = fetch_lfw_people(
        data_home=data_dir,
        min_faces_per_person=min_faces_per_person,
        resize=0.5,  # Resize factor (will resize to 128x128 later)
        color=False,  # Grayscale
        download_if_missing=True
    )
    
    images = lfw_people.images
    labels = lfw_people.target
    target_names = lfw_people.target_names
    
    print(f"Downloaded {len(images)} images from {len(target_names)} people")
    print(f"Image shape: {images[0].shape}")
    
    return images, labels, target_names


def preprocess_images(images: np.ndarray, target_size: Tuple[int, int] = (128, 128)) -> np.ndarray:
    """
    Preprocess images: resize and normalize to [0, 1].
    
    Args:
        images: Array of images (N, H, W)
        target_size: Target size (height, width)
        
    Returns:
        Preprocessed images (N, H, W) normalized to [0, 1]
    """
    print(f"Preprocessing {len(images)} images to size {target_size}...")
    
    processed = []
    for img in images:
        # Resize to target size
        resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
        # Normalize to [0, 1]
        normalized = resized.astype(np.float32) / 255.0
        processed.append(normalized)
    
    return np.array(processed)


def _collect_folder_images(
    root: Path,
    target_size: Tuple[int, int],
    dataset_name: str,
    extensions: Iterable[str] = (".jpg", ".jpeg", ".png")
) -> Tuple[List[np.ndarray], List[int], List[str]]:
    """
    Load images from a folder structure: root/person_name/*.jpg

    Args:
        root: Base directory containing class subfolders.
        target_size: Resize target (H, W).
        dataset_name: Prefix to avoid label collisions across datasets.
        extensions: Allowed file extensions.

    Returns:
        images: list of HxW float32 arrays in [0,1]
        labels: list of integer labels
        class_names: list mapping label -> class name
    """
    images: List[np.ndarray] = []
    labels: List[int] = []
    class_names: List[str] = []

    if not root.exists():
        print(f"[WARN] Skipping missing dataset folder: {root}")
        return images, labels, class_names

    # Collect subfolders as classes
    class_dirs = [d for d in root.iterdir() if d.is_dir()]
    if not class_dirs:
        print(f"[WARN] No class subfolders found in {root}. Expected root/person/*.jpg")
        return images, labels, class_names

    class_dirs.sort()
    for class_dir in class_dirs:
        class_name = f"{dataset_name}:{class_dir.name}"
        class_idx = len(class_names)
        class_names.append(class_name)

        for img_path in class_dir.rglob("*"):
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in extensions:
                continue

            # Read as grayscale to keep parity with LFW
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
            normalized = resized.astype(np.float32) / 255.0
            images.append(normalized)
            labels.append(class_idx)

    print(f"[OK] Loaded {len(images)} images from {root} across {len(class_names)} classes")
    return images, labels, class_names


def load_multi_dataset(
    enable_lfw: bool = True,
    lfw_min_faces_per_person: int = 20,
    folder_datasets: Optional[List[Dict]] = None,
    target_size: Tuple[int, int] = (128, 128),
    test_size: float = 0.2,
    batch_size: int = 32,
    data_dir: str = "data",
    random_state: int = 42
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Load and combine multiple face datasets into unified train/test loaders.

    Supported sources:
      - LFW via sklearn (grayscale, resized to target_size)
      - Any local folder arranged as root/person_name/*.jpg|png
        (labels are namespaced with dataset name to avoid collisions)

    Args:
        enable_lfw: Whether to include LFW via sklearn.
        lfw_min_faces_per_person: Min faces per person for LFW.
        folder_datasets: List of dicts with keys:
            {'path': 'data/celeba_small', 'name': 'celeba', 'enabled': True}
        target_size: Resize target (H, W).
        test_size: Train/val split ratio.
        batch_size: Batch size.
        data_dir: Base dir for LFW cache.
        random_state: Random seed for split.

    Returns:
        train_loader, val_loader, class_names (list mapping label->name)
    """
    images: List[np.ndarray] = []
    labels: List[int] = []
    class_names: List[str] = []

    # 1) LFW
    if enable_lfw:
        lfw_images, lfw_labels, lfw_names = download_lfw_dataset(
            min_faces_per_person=lfw_min_faces_per_person,
            data_dir=data_dir
        )
        lfw_images = preprocess_images(lfw_images, target_size=target_size)

        # Offset labels so they don't collide with folder datasets
        offset = len(class_names)
        class_names.extend([f"lfw:{n}" for n in lfw_names])
        images.extend(list(lfw_images))
        labels.extend([int(l) + offset for l in lfw_labels])

        print(f"[OK] Added LFW: {len(lfw_images)} images, {len(lfw_names)} classes")

    # 2) Folder datasets
    folder_datasets = folder_datasets or []
    for cfg in folder_datasets:
        if not cfg.get("enabled", True):
            continue
        path = Path(cfg["path"])
        name = cfg.get("name", path.name)

        folder_images, folder_labels, folder_classes = _collect_folder_images(
            root=path,
            target_size=target_size,
            dataset_name=name
        )
        if not folder_images:
            continue

        offset = len(class_names)
        class_names.extend(folder_classes)
        images.extend(folder_images)
        labels.extend([l + offset for l in folder_labels])

    if not images:
        raise RuntimeError("No images loaded. Enable LFW or provide valid folder datasets.")

    images_np = np.stack(images, axis=0)
    labels_np = np.array(labels, dtype=np.int64)

    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        images_np, labels_np,
        test_size=test_size,
        random_state=random_state,
        stratify=labels_np
    )

    print(f"Combined train/val split -> Train: {len(X_train)}, Val: {len(X_val)}")

    train_dataset = LFWDataset(X_train, y_train)
    val_dataset = LFWDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return train_loader, val_loader, class_names


def create_dataloaders(
    images: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    batch_size: int = 32,
    random_state: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test DataLoaders.
    
    Args:
        images: Array of images (N, H, W)
        labels: Array of labels (N,)
        test_size: Proportion of test set
        batch_size: Batch size for DataLoader
        random_state: Random seed
        
    Returns:
        train_loader: Training DataLoader
        test_loader: Test DataLoader
    """
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels
    )
    
    print(f"Train set: {len(X_train)} images")
    print(f"Test set: {len(X_test)} images")
    
    # Create datasets
    train_dataset = LFWDataset(X_train, y_train)
    test_dataset = LFWDataset(X_test, y_test)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, test_loader


def load_lfw_pipeline(
    min_faces_per_person: int = 20,
    target_size: Tuple[int, int] = (128, 128),
    test_size: float = 0.2,
    batch_size: int = 32,
    data_dir: str = "data"
) -> Tuple[DataLoader, DataLoader, list]:
    """
    Complete pipeline: download, preprocess, and create DataLoaders.
    
    Returns:
        train_loader: Training DataLoader
        test_loader: Test DataLoader
        target_names: List of person names
    """
    # Download dataset
    images, labels, target_names = download_lfw_dataset(
        min_faces_per_person=min_faces_per_person,
        data_dir=data_dir
    )
    
    # Preprocess images
    processed_images = preprocess_images(images, target_size=target_size)
    
    # Create DataLoaders
    train_loader, test_loader = create_dataloaders(
        processed_images,
        labels,
        test_size=test_size,
        batch_size=batch_size
    )
    
    return train_loader, test_loader, target_names


if __name__ == "__main__":
    # Test the dataset loading
    train_loader, test_loader, target_names = load_lfw_pipeline()
    
    # Print sample batch
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        print(f"Image range: [{images.min():.3f}, {images.max():.3f}]")
        break

