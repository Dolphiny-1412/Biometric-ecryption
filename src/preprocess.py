"""
Preprocessing pipeline for face images.
Includes face alignment, resize, normalization, and augmentation.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, Optional
import os


class FaceAligner:
    """Simple face alignment using OpenCV Haar cascade."""
    
    def __init__(self, cascade_path: Optional[str] = None):
        """
        Args:
            cascade_path: Path to Haar cascade XML file. If None, uses default.
        """
        if cascade_path is None:
            # Try to find the cascade file
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"Haar cascade file not found: {cascade_path}")
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
    
    def detect_face(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect face in image.
        
        Args:
            image: Grayscale image (H, W)
            
        Returns:
            (x, y, w, h) bounding box or None if no face detected
        """
        # Ensure image is uint8
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        faces = self.face_cascade.detectMultiScale(
            image,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        if len(faces) > 0:
            # Return the largest face
            largest_face = max(faces, key=lambda x: x[2] * x[3])
            return tuple(largest_face)
        return None
    
    def align_face(self, image: np.ndarray, target_size: Tuple[int, int] = (128, 128)) -> np.ndarray:
        """
        Align and crop face from image.
        
        Args:
            image: Grayscale image (H, W)
            target_size: Target output size (H, W)
            
        Returns:
            Aligned face image
        """
        face_bbox = self.detect_face(image)
        
        if face_bbox is None:
            # If no face detected, just resize the whole image
            return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        
        x, y, w, h = face_bbox
        
        # Extract face region with some padding
        padding = int(min(w, h) * 0.2)
        x_start = max(0, x - padding)
        y_start = max(0, y - padding)
        x_end = min(image.shape[1], x + w + padding)
        y_end = min(image.shape[0], y + h + padding)
        
        face_roi = image[y_start:y_end, x_start:x_end]
        
        # Resize to target size
        aligned = cv2.resize(face_roi, target_size, interpolation=cv2.INTER_AREA)
        
        return aligned


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to [0, 1] range.
    
    Args:
        image: Image array
        
    Returns:
        Normalized image
    """
    if image.max() > 1.0:
        image = image.astype(np.float32) / 255.0
    return image.astype(np.float32)


class ImageAugmentation:
    """Image augmentation for training."""
    
    @staticmethod
    def random_flip(image: torch.Tensor, p: float = 0.5) -> torch.Tensor:
        """Random horizontal flip."""
        if torch.rand(1) < p:
            return torch.flip(image, dims=[-1])
        return image
    
    @staticmethod
    def random_brightness(image: torch.Tensor, factor: float = 0.2) -> torch.Tensor:
        """Random brightness adjustment."""
        if len(image.shape) == 3:
            # (C, H, W)
            brightness = 1.0 + torch.rand(1).item() * 2 * factor - factor
            return torch.clamp(image * brightness, 0, 1)
        return image
    
    @staticmethod
    def random_noise(image: torch.Tensor, std: float = 0.05) -> torch.Tensor:
        """Add random Gaussian noise."""
        noise = torch.randn_like(image) * std
        return torch.clamp(image + noise, 0, 1)
    
    @staticmethod
    def augment(image: torch.Tensor, apply_flip: bool = True, apply_brightness: bool = True, apply_noise: bool = True) -> torch.Tensor:
        """
        Apply random augmentations to image.
        
        Args:
            image: Image tensor (C, H, W) or (H, W)
            apply_flip: Whether to apply random flip
            apply_brightness: Whether to apply brightness adjustment
            apply_noise: Whether to add noise
            
        Returns:
            Augmented image
        """
        if apply_flip:
            image = ImageAugmentation.random_flip(image)
        if apply_brightness:
            image = ImageAugmentation.random_brightness(image)
        if apply_noise:
            image = ImageAugmentation.random_noise(image)
        
        return image


def preprocess_pipeline(
    images: np.ndarray,
    align_faces: bool = True,
    target_size: Tuple[int, int] = (128, 128),
    normalize: bool = True
) -> np.ndarray:
    """
    Complete preprocessing pipeline.
    
    Args:
        images: Array of images (N, H, W)
        align_faces: Whether to perform face alignment
        target_size: Target size (H, W)
        normalize: Whether to normalize to [0, 1]
        
    Returns:
        Preprocessed images (N, H, W)
    """
    print(f"Preprocessing {len(images)} images...")
    
    processed = []
    aligner = FaceAligner() if align_faces else None
    
    for i, img in enumerate(images):
        # Ensure image is in correct format
        if img.max() <= 1.0:
            img_uint8 = (img * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        
        # Face alignment
        if align_faces and aligner:
            try:
                img_processed = aligner.align_face(img_uint8, target_size=target_size)
            except:
                # Fallback to simple resize if alignment fails
                img_processed = cv2.resize(img_uint8, target_size, interpolation=cv2.INTER_AREA)
        else:
            img_processed = cv2.resize(img_uint8, target_size, interpolation=cv2.INTER_AREA)
        
        # Normalize
        if normalize:
            img_processed = normalize_image(img_processed)
        else:
            img_processed = img_processed.astype(np.float32)
        
        processed.append(img_processed)
        
        if (i + 1) % 1000 == 0:
            print(f"Processed {i + 1}/{len(images)} images...")
    
    return np.array(processed)


if __name__ == "__main__":
    # Test preprocessing
    test_image = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    aligner = FaceAligner()
    aligned = aligner.align_face(test_image)
    print(f"Original shape: {test_image.shape}, Aligned shape: {aligned.shape}")

