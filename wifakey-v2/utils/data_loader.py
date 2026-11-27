"""
Data loading utilities for face datasets.
"""

import os
import cv2
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path


class DataLoader:
    """
    Utility class for loading face image datasets.
    """
    
    @staticmethod
    def load_images_from_directory(directory: str,
                                  extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.pgm')) -> List[Tuple[str, np.ndarray]]:
        """
        Load all images from a directory.
        
        Args:
            directory: Path to directory containing images
            extensions: Tuple of valid file extensions
            
        Returns:
            List of (filepath, image) tuples
        """
        images = []
        directory = Path(directory)
        
        if not directory.exists():
            raise ValueError(f"Directory does not exist: {directory}")
        
        for filepath in directory.rglob('*'):
            if filepath.suffix.lower() in extensions:
                image = cv2.imread(str(filepath))
                if image is not None:
                    images.append((str(filepath), image))
        
        return images
    
    @staticmethod
    def load_orl_dataset(dataset_path: str) -> List[Tuple[str, np.ndarray]]:
        """
        Load ORL Face Dataset.
        Expected structure: dataset_path/s{subject_id}/{image_id}.pgm
        
        Args:
            dataset_path: Path to ORL dataset root directory
            
        Returns:
            List of (filepath, image) tuples
        """
        images = []
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            raise ValueError(f"ORL dataset path does not exist: {dataset_path}")
        
        # ORL dataset typically has structure: s1, s2, ..., s40
        for subject_dir in sorted(dataset_path.iterdir()):
            if subject_dir.is_dir() and subject_dir.name.startswith('s'):
                for image_file in sorted(subject_dir.glob('*.pgm')):
                    image = cv2.imread(str(image_file), cv2.IMREAD_GRAYSCALE)
                    if image is not None:
                        images.append((str(image_file), image))
        
        return images
    

    @staticmethod
    def load_casia_dataset(dataset_path: str) -> List[Tuple[str, np.ndarray]]:
        """
        Load CASIA Face Dataset.
        
        Args:
            dataset_path: Path to CASIA dataset root directory
            
        Returns:
            List of (filepath, image) tuples
        """
        images = []
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            raise ValueError(f"CASIA dataset path does not exist: {dataset_path}")
        
        # CASIA dataset structure varies, search for images
        extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        for filepath in dataset_path.rglob('*'):
            if filepath.suffix.lower() in extensions:
                image = cv2.imread(str(filepath))
                if image is not None:
                    images.append((str(filepath), image))
        
        return images
    
    @staticmethod
    def organize_by_subject(images: List[Tuple[str, np.ndarray]]) -> dict:
        """
        Organize images by subject ID (extracted from filename or path).
        
        Args:
            images: List of (filepath, image) tuples
            
        Returns:
            Dictionary mapping subject_id to list of (filepath, image) tuples
        """
        subjects = {}
        
        for filepath, image in images:
            # Try to extract subject ID from path
            # For ORL: s1/image1.pgm -> subject_id = 's1'
            path_parts = Path(filepath).parts
            subject_id = None
            
            for part in path_parts:
                if part.startswith('s') and part[1:].isdigit():
                    subject_id = part
                    break
            
            if subject_id is None:
                # Use directory name as subject ID
                subject_id = Path(filepath).parent.name
            
            if subject_id not in subjects:
                subjects[subject_id] = []
            
            subjects[subject_id].append((filepath, image))
        
        return subjects
    
    @staticmethod
    def create_train_test_split(images: List[Tuple[str, np.ndarray]],
                               train_ratio: float = 0.7,
                               organize_by_subject: bool = True) -> Tuple[List[Tuple[str, np.ndarray]], List[Tuple[str, np.ndarray]]]:
        """
        Create train/test split.
        
        Args:
            images: List of (filepath, image) tuples
            train_ratio: Ratio of training data
            organize_by_subject: If True, split by subject to avoid data leakage
            
        Returns:
            Tuple of (train_images, test_images)
        """
        if organize_by_subject:
            subjects = DataLoader.organize_by_subject(images)
            train_images = []
            test_images = []
            
            for subject_id, subject_images in subjects.items():
                n_train = int(len(subject_images) * train_ratio)
                train_images.extend(subject_images[:n_train])
                test_images.extend(subject_images[n_train:])
            
            return train_images, test_images
        else:
            # Random split
            np.random.seed(42)
            indices = np.random.permutation(len(images))
            n_train = int(len(images) * train_ratio)
            train_indices = indices[:n_train]
            test_indices = indices[n_train:]
            
            train_images = [images[i] for i in train_indices]
            test_images = [images[i] for i in test_indices]
            
            return train_images, test_images

