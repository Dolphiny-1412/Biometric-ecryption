"""
Visualization Module
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm


def visualize_encryption_results(original_image, binary_hash_image, encrypted_template_image, 
                                 face_like_image, save_path=None):
    """
    Create comprehensive visualization of all encryption outputs.
    
    Args:
        original_image: Original preprocessed image (numpy array, shape (H, W))
        binary_hash_image: Binary hash visualization (numpy array, shape (16, 16))
        encrypted_template_image: Encrypted template visualization (numpy array, shape (16, 16))
        face_like_image: Face-like encrypted image (numpy array, shape (H, W))
        save_path: Path to save figure (optional)
    
    Returns:
        matplotlib.figure.Figure: Figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # Original image
    axes[0, 0].imshow(original_image, cmap='gray')
    axes[0, 0].set_title('Original Face Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Binary hash image
    axes[0, 1].imshow(binary_hash_image, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    axes[0, 1].set_title('Binary Hash Code (16×16)', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Encrypted template image
    axes[1, 0].imshow(encrypted_template_image, cmap='hot', vmin=0, vmax=1, interpolation='nearest')
    axes[1, 0].set_title('Encrypted Biometric Template', fontsize=14, fontweight='bold', color='red')
    axes[1, 0].axis('off')
    
    # Face-like encrypted image
    axes[1, 1].imshow(face_like_image, cmap='gray', vmin=0, vmax=1)
    axes[1, 1].set_title('Face-Like Encrypted Image\n(Non-Recoverable)', 
                        fontsize=14, fontweight='bold', color='blue')
    axes[1, 1].axis('off')
    
    plt.suptitle('Randomized Multi-Layer Face Encryption Results', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig

