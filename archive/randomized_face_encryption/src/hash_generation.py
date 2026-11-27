"""
Hash Generation Module
Continuous and Binary Hash Generation
"""

import numpy as np
import torch
import torch.nn as nn


class HashGenerator(nn.Module):
    """
    Hash generator: maps features to continuous hash, then binary hash.
    """
    
    def __init__(self, input_dim=512, hash_bits=256):
        super(HashGenerator, self).__init__()
        self.hash_bits = hash_bits
        self.fc = nn.Linear(input_dim, hash_bits)
        # Initialize weights
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
    
    def forward(self, features):
        """
        Generate continuous and binary hash.
        
        Args:
            features: Feature vector (numpy array or torch tensor)
        
        Returns:
            continuous_hash: Continuous hash in [-1, 1]
            binary_hash: Binary hash in {0, 1}
        """
        if isinstance(features, np.ndarray):
            features = torch.FloatTensor(features)
        
        if len(features.shape) == 1:
            features = features.unsqueeze(0)
        
        # Generate continuous hash
        continuous_hash = torch.tanh(self.fc(features))
        
        # Generate binary hash
        binary_hash = (continuous_hash >= 0).float()
        
        return continuous_hash.squeeze(), binary_hash.squeeze()


def generate_hash(features, model=None, device='cpu'):
    """
    Generate continuous and binary hash from features.
    
    Args:
        features: Feature vector (numpy array, shape (d,))
        model: HashGenerator model (if None, creates new)
        device: Device to run on
    
    Returns:
        continuous_hash: numpy array, shape (hash_bits,)
        binary_hash: numpy array, shape (hash_bits,)
    """
    if model is None:
        model = HashGenerator(input_dim=len(features), hash_bits=256)
        model.eval()
    
    model = model.to(device)
    
    # Generate hash
    with torch.no_grad():
        continuous_hash, binary_hash = model(features)
        continuous_hash = continuous_hash.cpu().numpy()
        binary_hash = binary_hash.cpu().numpy()
    
    return continuous_hash, binary_hash


def visualize_binary_hash(binary_hash, image_size=(16, 16)):
    """
    Visualize binary hash as image.
    
    Args:
        binary_hash: Binary hash vector (numpy array, shape (n,))
        image_size: Output image size (height, width)
    
    Returns:
        numpy.ndarray: Image array, shape (H, W)
    """
    n = len(binary_hash)
    h, w = image_size
    
    # Reshape to image
    if n == h * w:
        hash_image = binary_hash.reshape(h, w)
    else:
        # Pad or truncate
        if n < h * w:
            padded = np.pad(binary_hash, (0, h * w - n), mode='constant')
        else:
            padded = binary_hash[:h * w]
        hash_image = padded.reshape(h, w)
    
    return hash_image

