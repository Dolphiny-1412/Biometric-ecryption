"""
Deep Feature Hashing (DFH) model implementation.
CNN architecture that maps face images to binary hash codes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class DFHModel(nn.Module):
    """
    Deep Feature Hashing model for biometric encryption.
    
    Architecture:
    - Convolutional layers for feature extraction
    - Global Average Pooling
    - Fully connected layers
    - Hash layer with tanh activation and thresholding
    """
    
    def __init__(
        self,
        input_size: Tuple[int, int] = (128, 128),
        num_classes: int = 100,
        hash_bits: int = 256,
        dropout: float = 0.5
    ):
        """
        Args:
            input_size: Input image size (H, W)
            num_classes: Number of person classes
            hash_bits: Length of binary hash code
            dropout: Dropout probability
        """
        super(DFHModel, self).__init__()
        
        self.hash_bits = hash_bits
        self.num_classes = num_classes
        
        # Feature extraction layers
        # Conv Block 1
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)  # 128x128 -> 64x64
        
        # Conv Block 2
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)  # 64x64 -> 32x32
        
        # Conv Block 3
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)  # 32x32 -> 16x16
        
        # Conv Block 4
        self.conv7 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn7 = nn.BatchNorm2d(512)
        self.conv8 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn8 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(2, 2)  # 16x16 -> 8x8
        
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # (B, 512, 8, 8) -> (B, 512, 1, 1)
        
        # Feature vector
        self.fc1 = nn.Linear(512, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(dropout)
        
        # Hash layer - outputs continuous values in [-1, 1]
        self.hash_layer = nn.Linear(512, hash_bits)
        
        # Classification head
        self.classifier = nn.Linear(hash_bits, num_classes)
        
    def forward(self, x: torch.Tensor, return_hash: bool = False) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass.
        
        Args:
            x: Input images (B, 1, H, W)
            return_hash: Whether to return hash code
            
        Returns:
            If return_hash=False: (logits, continuous_hash)
            If return_hash=True: (logits, continuous_hash, binary_hash)
        """
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        
        x = F.relu(self.bn7(self.conv7(x)))
        x = F.relu(self.bn8(self.conv8(x)))
        x = self.pool4(x)
        
        # Global Average Pooling
        x = self.global_pool(x)  # (B, 512, 1, 1)
        x = x.view(x.size(0), -1)  # (B, 512)
        
        # Fully connected layers
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout1(x)
        
        # Hash layer - tanh activation to get values in [-1, 1]
        continuous_hash = torch.tanh(self.hash_layer(x))  # (B, hash_bits)
        
        # Binary hash code (threshold at 0)
        binary_hash = (continuous_hash > 0).float()  # (B, hash_bits)
        
        # Classification
        logits = self.classifier(continuous_hash)
        
        if return_hash:
            return logits, continuous_hash, binary_hash
        return logits, continuous_hash
    
    def get_hash_code(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get binary hash code for input images.
        
        Args:
            x: Input images (B, 1, H, W)
            
        Returns:
            Binary hash codes (B, hash_bits)
        """
        self.eval()
        with torch.no_grad():
            _, _, binary_hash = self.forward(x, return_hash=True)
        return binary_hash


def create_model(
    num_classes: int,
    hash_bits: int = 256,
    input_size: Tuple[int, int] = (128, 128)
) -> DFHModel:
    """
    Create and initialize DFH model.
    
    Args:
        num_classes: Number of person classes
        hash_bits: Length of hash code
        input_size: Input image size
        
    Returns:
        Initialized DFH model
    """
    model = DFHModel(
        input_size=input_size,
        num_classes=num_classes,
        hash_bits=hash_bits,
        dropout=0.5
    )
    
    # Initialize weights
    def init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    
    model.apply(init_weights)
    
    return model


if __name__ == "__main__":
    # Test model
    model = create_model(num_classes=100, hash_bits=256)
    
    # Test forward pass
    x = torch.randn(4, 1, 128, 128)
    logits, continuous_hash, binary_hash = model(x, return_hash=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Continuous hash shape: {continuous_hash.shape}")
    print(f"Binary hash shape: {binary_hash.shape}")
    print(f"Binary hash range: [{binary_hash.min()}, {binary_hash.max()}]")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

