"""
Image Preprocessing Module
Implements classical image processing techniques for face image preprocessing.
Inspired by WiFaKey paper preprocessing pipeline.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class Preprocessor:
    """
    Preprocessor for face images using classical image processing techniques.
    Performs grayscale conversion, Gaussian blur, histogram equalization,
    and normalization operations.
    """
    
    def __init__(self, target_size: Tuple[int, int] = (100, 100)):
        """
        Initialize the preprocessor.
        
        Args:
            target_size: Target size for image resizing (width, height)
        """
        self.target_size = target_size
    
    def load_image(self, image_path: str) -> np.ndarray:
        """
        Load an image from file path.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Loaded image as numpy array (BGR format)
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        return image
    
    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Convert image to grayscale.
        
        Args:
            image: Input image (BGR or RGB)
            
        Returns:
            Grayscale image
        """
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def resize(self, image: np.ndarray, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Resize image to target size.
        
        Args:
            image: Input image
            size: Target size (width, height). If None, uses self.target_size
            
        Returns:
            Resized image
        """
        if size is None:
            size = self.target_size
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    
    def gaussian_blur(self, image: np.ndarray, kernel_size: Tuple[int, int] = (5, 5),
                     sigma: float = 1.0) -> np.ndarray:
        """
        Apply Gaussian blur to reduce noise and smooth the image.
        
        Args:
            image: Input image
            kernel_size: Size of the Gaussian kernel (width, height) - must be odd
            sigma: Standard deviation for Gaussian kernel
            
        Returns:
            Blurred image
        """
        # Ensure kernel size is odd
        kx, ky = kernel_size
        if kx % 2 == 0:
            kx += 1
        if ky % 2 == 0:
            ky += 1
        
        return cv2.GaussianBlur(image, (kx, ky), sigma)
    
    def histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """
        Apply histogram equalization to enhance contrast.
        Improves the distribution of pixel intensities.
        
        Args:
            image: Input grayscale image
            
        Returns:
            Image with enhanced contrast
        """
        return cv2.equalizeHist(image)
    
    def normalize(self, image: np.ndarray, method: str = 'minmax') -> np.ndarray:
        """
        Normalize image pixel values.
        
        Args:
            image: Input image
            method: Normalization method
                - 'minmax': Normalize to [0, 1]
                - 'zscore': Zero-mean, unit variance normalization
                - 'l2': L2 normalization
                
        Returns:
            Normalized image
        """
        if method == 'minmax':
            # Min-max normalization to [0, 1]
            img_min = image.min()
            img_max = image.max()
            if img_max > img_min:
                normalized = (image.astype(np.float32) - img_min) / (img_max - img_min)
            else:
                normalized = image.astype(np.float32)
            return normalized
        
        elif method == 'zscore':
            # Zero-mean, unit variance normalization
            mean = image.mean()
            std = image.std()
            if std > 0:
                normalized = (image.astype(np.float32) - mean) / std
            else:
                normalized = image.astype(np.float32) - mean
            return normalized
        
        elif method == 'l2':
            # L2 normalization
            norm = np.linalg.norm(image)
            if norm > 0:
                normalized = image.astype(np.float32) / norm
            else:
                normalized = image.astype(np.float32)
            return normalized
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def preprocess(self, image: np.ndarray, apply_blur: bool = True,
                  apply_equalization: bool = True,
                  normalize_method: Optional[str] = 'minmax') -> np.ndarray:
        """
        Complete preprocessing pipeline.
        
        Args:
            image: Input image
            apply_blur: Whether to apply Gaussian blur
            apply_equalization: Whether to apply histogram equalization
            normalize_method: Normalization method ('minmax', 'zscore', 'l2', or None)
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        processed = self.to_grayscale(image)
        
        # Resize to target size
        processed = self.resize(processed)
        
        # Apply Gaussian blur for noise reduction
        if apply_blur:
            processed = self.gaussian_blur(processed)
        
        # Apply histogram equalization for contrast enhancement
        if apply_equalization:
            processed = self.histogram_equalization(processed)
        
        # Normalize pixel values
        if normalize_method:
            processed = self.normalize(processed, method=normalize_method)
        
        return processed
    
    def preprocess_from_path(self, image_path: str, apply_blur: bool = True,
                            apply_equalization: bool = True,
                            normalize_method: Optional[str] = 'minmax') -> np.ndarray:
        """
        Load and preprocess image from file path.
        
        Args:
            image_path: Path to image file
            apply_blur: Whether to apply Gaussian blur
            apply_equalization: Whether to apply histogram equalization
            normalize_method: Normalization method
            
        Returns:
            Preprocessed image
        """
        image = self.load_image(image_path)
        return self.preprocess(image, apply_blur, apply_equalization, normalize_method)


