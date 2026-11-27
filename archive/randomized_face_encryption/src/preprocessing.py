"""
Image Preprocessing Module
"""

import numpy as np
import cv2
import torch
from PIL import Image


def preprocess_image(image, target_size=(128, 128)):
    """
    Preprocess face image: convert to grayscale, resize, normalize.
    
    Args:
        image: Input image (numpy array, PIL Image, or file path)
        target_size: Target size (height, width)
    
    Returns:
        numpy.ndarray: Preprocessed image in [0, 1] range, shape (H, W)
    """
    # Load image if path provided
    if isinstance(image, str):
        image = Image.open(image)
    
    # Convert PIL to numpy
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Convert to grayscale if RGB
    if len(image.shape) == 3:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    
    # Resize to target size
    image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    
    # Normalize to [0, 1]
    if image.dtype != np.float32:
        image = image.astype(np.float32)
    
    if image.max() > 1.0:
        image = image / 255.0
    
    return image

