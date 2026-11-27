"""
CNN Feature Extraction Module
"""

import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np


class SimpleCNNFeatureExtractor(nn.Module):
    """
    Simple CNN for feature extraction.
    Outputs 512-dimensional feature vector.
    """
    
    def __init__(self, output_dim=512):
        super(SimpleCNNFeatureExtractor, self).__init__()
        self.output_dim = output_dim
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, stride=2)
        
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, stride=2)
        
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Fully connected layer
        self.fc = nn.Linear(512, output_dim)
        
    def forward(self, x):
        """Forward pass."""
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool2(x)
        
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.pool3(x)
        
        x = torch.relu(self.bn4(self.conv4(x)))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        x = self.fc(x)
        return x


def extract_features(image, model=None, device='cpu'):
    """
    Extract feature vector from preprocessed image.
    
    Args:
        image: Preprocessed image (numpy array, shape (H, W))
        model: Feature extraction model (if None, creates new)
        device: Device to run on ('cpu' or 'cuda')
    
    Returns:
        numpy.ndarray: Feature vector of shape (d,)
    """
    if model is None:
        model = SimpleCNNFeatureExtractor(output_dim=512)
        model.eval()
    
    model = model.to(device)
    
    # Convert to tensor
    if isinstance(image, np.ndarray):
        image_tensor = torch.FloatTensor(image).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    else:
        image_tensor = image
    
    image_tensor = image_tensor.to(device)
    
    # Extract features
    with torch.no_grad():
        features = model(image_tensor)
        features = features.cpu().numpy().flatten()
    
    return features

