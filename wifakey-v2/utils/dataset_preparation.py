"""
Dataset Preparation Module
Downloads and prepares face datasets for biometric key generation.
Supports ORL, LFW, and custom datasets.
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional
import urllib.request
import zipfile
import shutil
from sklearn.model_selection import train_test_split


class DatasetPreparation:
    """
    Handles dataset download, preprocessing, and organization.
    """
    
    def __init__(self, data_dir: str = "data", random_seed: int = 42):
        """
        Initialize dataset preparation.
        
        Args:
            data_dir: Root directory for datasets
            random_seed: Random seed for reproducibility
        """
        self.data_dir = Path(data_dir)
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # Create data directory
        self.data_dir.mkdir(exist_ok=True)
    
    def download_lfw_sample(self, num_images: int = 1000) -> str:
        """
        Download a sample of LFW (Labeled Faces in the Wild) dataset.
        Note: Full LFW requires manual download from official source.
        This function provides instructions and structure.
        
        Args:
            num_images: Target number of images (for structure setup)
            
        Returns:
            Path to LFW dataset directory
        """
        lfw_dir = self.data_dir / "lfw"
        lfw_dir.mkdir(exist_ok=True)
        
        print("=" * 60)
        print("LFW Dataset Setup")
        print("=" * 60)
        print("\nTo download LFW dataset:")
        print("1. Visit: http://vis-www.cs.umass.edu/lfw/")
        print("2. Download 'All images as gzipped tar file'")
        print("3. Extract to:", lfw_dir)
        print("4. Structure should be: lfw/name1/image1.jpg, lfw/name2/image2.jpg, etc.")
        print("\nAlternatively, use ORL dataset which is included.")
        print("=" * 60)
        
        return str(lfw_dir)
    
    def prepare_orl_dataset(self, orl_path: Optional[str] = None) -> str:
        """
        Prepare ORL Face Dataset.
        Expected structure: orl_path/s1/image1.pgm, s2/image1.pgm, etc.
        
        Args:
            orl_path: Path to ORL dataset. If None, uses data/orl_faces
            
        Returns:
            Path to prepared ORL dataset
        """
        if orl_path is None:
            orl_path = self.data_dir / "orl_faces"
        else:
            orl_path = Path(orl_path)
        
        if not orl_path.exists():
            print(f"ORL dataset not found at {orl_path}")
            print("\nTo set up ORL dataset:")
            print("1. Download from: https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html")
            print("2. Extract to:", orl_path)
            print("3. Structure: orl_faces/s1/, orl_faces/s2/, ..., orl_faces/s40/")
            return str(orl_path)
        
        print(f"ORL dataset found at {orl_path}")
        return str(orl_path)
    
    def preprocess_image(self, image: np.ndarray, target_size: Tuple[int, int] = (112, 112)) -> np.ndarray:
        """
        Preprocess a single image.
        
        Args:
            image: Input image
            target_size: Target size (width, height)
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Resize
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        return image
    
    def load_dataset(self, dataset_name: str, target_size: Tuple[int, int] = (112, 112)) -> List[Tuple[str, np.ndarray, str]]:
        """
        Load and preprocess dataset.
        
        Args:
            dataset_name: 'orl' or 'lfw' or 'custom'
            target_size: Target image size
            
        Returns:
            List of (filepath, image, subject_id) tuples
        """
        dataset_path = None
        
        if dataset_name.lower() == 'orl':
            dataset_path = self.prepare_orl_dataset()
        elif dataset_name.lower() == 'lfw':
            dataset_path = self.data_dir / "lfw"
            if not dataset_path.exists():
                dataset_path = self.download_lfw_sample()
        elif dataset_name.lower() == 'casia':
            dataset_path = self.data_dir / "Casia"
            if not dataset_path.exists():
                dataset_path = self.data_dir / "casia"
        elif dataset_name.lower() == 'custom':
            dataset_path = self.data_dir / "images"
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}. Use 'orl', 'lfw', 'casia', or 'custom'")
        
        dataset_path = Path(dataset_path)
        if not dataset_path.exists():
            raise ValueError(f"Dataset path does not exist: {dataset_path}")
        
        images = []
        extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.pgm')
        
        # Load images
        for filepath in dataset_path.rglob('*'):
            if filepath.suffix.lower() in extensions:
                image = cv2.imread(str(filepath))
                if image is not None:
                    # Preprocess
                    processed = self.preprocess_image(image, target_size)
                    
                    # Extract subject ID
                    subject_id = self._extract_subject_id(filepath, dataset_name)
                    
                    images.append((str(filepath), processed, subject_id))
        
        print(f"Loaded {len(images)} images from {dataset_name} dataset")
        return images
    
    def _extract_subject_id(self, filepath: Path, dataset_name: str) -> str:
        """
        Extract subject ID from filepath.
        
        Args:
            filepath: Image file path
            dataset_name: Dataset name
            
        Returns:
            Subject ID string
        """
        if dataset_name.lower() == 'orl':
            # ORL: s1/image1.pgm -> s1
            for part in filepath.parts:
                if part.startswith('s') and part[1:].isdigit():
                    return part
        elif dataset_name.lower() == 'lfw':
            # LFW: name/image.jpg -> name
            return filepath.parent.name
        elif dataset_name.lower() == 'casia':
            # CASIA: try to extract subject ID from path
            # Common structures: subject_id/image.jpg or folder/subject_id/image.jpg
            parts = filepath.parts
            for part in parts:
                # Look for numeric or alphanumeric subject IDs
                if part.isdigit() or (len(part) > 2 and part[0].isalpha() and part[1:].isdigit()):
                    return part
            return filepath.parent.name
        else:
            # Custom: use parent directory name
            return filepath.parent.name
        
        return "unknown"
    
    def get_train_test_split(self, dataset_name: str, train_ratio: float = 0.8,
                            stratify: bool = True) -> Tuple[List, List, pd.DataFrame]:
        """
        Split dataset into training and testing sets.
        
        Args:
            dataset_name: 'orl', 'lfw', or 'custom'
            train_ratio: Ratio of training data
            stratify: Whether to stratify by subject
            
        Returns:
            Tuple of (train_images, test_images, metadata_df)
        """
        # Load dataset
        images = self.load_dataset(dataset_name)
        
        if stratify:
            # Split by subject to avoid data leakage
            subjects = {}
            for filepath, image, subject_id in images:
                if subject_id not in subjects:
                    subjects[subject_id] = []
                subjects[subject_id].append((filepath, image, subject_id))
            
            train_images = []
            test_images = []
            
            for subject_id, subject_images in subjects.items():
                n_train = int(len(subject_images) * train_ratio)
                train_images.extend(subject_images[:n_train])
                test_images.extend(subject_images[n_train:])
        else:
            # Random split
            train_images, test_images = train_test_split(
                images, train_size=train_ratio, random_state=self.random_seed
            )
        
        # Create metadata DataFrame
        metadata = []
        for split_name, split_images in [('train', train_images), ('test', test_images)]:
            for filepath, image, subject_id in split_images:
                metadata.append({
                    'filepath': filepath,
                    'subject_id': subject_id,
                    'split': split_name,
                    'image_shape': image.shape
                })
        
        metadata_df = pd.DataFrame(metadata)
        
        # Save metadata
        metadata_path = self.data_dir / f"{dataset_name}_metadata.csv"
        metadata_df.to_csv(metadata_path, index=False)
        print(f"Metadata saved to {metadata_path}")
        
        print(f"\nDataset Split:")
        print(f"  Training: {len(train_images)} images")
        print(f"  Testing: {len(test_images)} images")
        print(f"  Total: {len(images)} images")
        
        return train_images, test_images, metadata_df
    
    def save_preprocessed_dataset(self, images: List[Tuple[str, np.ndarray, str]],
                                 output_dir: str, split_name: str = "all"):
        """
        Save preprocessed images to disk.
        
        Args:
            images: List of (filepath, image, subject_id) tuples
            output_dir: Output directory
            split_name: 'train', 'test', or 'all'
        """
        output_path = Path(output_dir) / split_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        for filepath, image, subject_id in images:
            # Create subject directory
            subject_dir = output_path / subject_id
            subject_dir.mkdir(exist_ok=True)
            
            # Save image
            filename = Path(filepath).name
            save_path = subject_dir / filename
            
            # Convert back to uint8 for saving
            image_uint8 = (image * 255).astype(np.uint8)
            cv2.imwrite(str(save_path), image_uint8)
        
        print(f"Saved {len(images)} preprocessed images to {output_path}")


def main():
    """Example usage of dataset preparation."""
    prep = DatasetPreparation(data_dir="data", random_seed=42)
    
    # Prepare ORL dataset
    print("\n" + "=" * 60)
    print("Preparing ORL Dataset")
    print("=" * 60)
    try:
        train_images, test_images, metadata = prep.get_train_test_split('orl', train_ratio=0.8)
        print(f"✓ ORL dataset prepared successfully")
        print(f"  Training: {len(train_images)} images")
        print(f"  Testing: {len(test_images)} images")
    except Exception as e:
        print(f"✗ Error: {e}")
        print("  Please ensure ORL dataset is in data/orl_faces/")
    
    # Instructions for LFW
    print("\n" + "=" * 60)
    print("LFW Dataset Instructions")
    print("=" * 60)
    prep.download_lfw_sample()


if __name__ == "__main__":
    main()

