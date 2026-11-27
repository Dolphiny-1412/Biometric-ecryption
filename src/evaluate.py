"""
Model evaluation script.
Computes metrics and generates visualizations.
"""

import torch
import numpy as np
import os
import json
from typing import Dict

import matplotlib.pyplot as plt

from dfh_model import DFHModel, create_model
from hash_encrypt import generate_hash_codes, encrypt_template
from metrics import compute_all_metrics, plot_roc_curve
from utils import load_checkpoint, save_json


def evaluate_model(
    model: DFHModel,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    save_dir: str = "results"
) -> Dict:
    """
    Evaluate model and compute all metrics.
    
    Args:
        model: Trained DFH model
        test_loader: Test DataLoader
        device: Device to run evaluation on
        save_dir: Directory to save results
        
    Returns:
        Dictionary with all metrics
    """
    print("Generating hash codes for test set...")
    hash_codes, labels = generate_hash_codes(model, test_loader, device)
    
    print(f"Generated {len(hash_codes)} hash codes")
    print(f"Hash code shape: {hash_codes.shape}")
    
    # Compute all metrics
    metrics, distances, is_genuine = compute_all_metrics(hash_codes, labels)
    
    # Plot ROC curve
    print("Generating ROC curve...")
    plot_roc_curve(distances, is_genuine, save_path=os.path.join(save_dir, "roc.png"))
    
    # Save metrics
    metrics_file = os.path.join(save_dir, "metrics.json")
    save_json(metrics, metrics_file)
    print(f"Metrics saved to {metrics_file}")
    
    # Print summary
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"EER: {metrics['EER']*100:.2f}%")
    print(f"GAR@FAR=0.01: {metrics['GAR_at_FAR_0.01']*100:.2f}%")
    print(f"GAR@FAR=0.001: {metrics['GAR_at_FAR_0.001']*100:.2f}%")
    print(f"Optimal Threshold: {metrics['optimal_threshold']:.4f}")
    print(f"GAR at Optimal: {metrics['GAR_at_optimal']*100:.2f}%")
    print("="*50)

    # Also generate a visual demo of encryption for presentation
    try:
        visualize_encryption_demo(model, test_loader, device, save_dir)
    except Exception as e:
        print(f"Warning: could not generate encryption visualization: {e}")
    
    return metrics


def _code_to_image_vector(code: np.ndarray) -> np.ndarray:
    """
    Convert a 1D binary/byte code vector into a square 2D image for visualization.
    Pads with zeros if needed to make a square.
    """
    code = code.astype(np.float32)
    length = code.shape[0]
    side = int(np.ceil(np.sqrt(length)))

    padded = np.zeros(side * side, dtype=np.float32)
    padded[:length] = code

    img = padded.reshape(side, side)
    return img


def visualize_encryption_demo(
    model: DFHModel,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    save_dir: str
) -> None:
    """
    Create a side-by-side image showing:
      1) Original face image
      2) Binary hash code as an image
      3) Encrypted hash code as an image

    This is meant for presentation to demonstrate how the image is turned into
    a code and then encrypted.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Take first batch and first sample
    try:
        images, labels = next(iter(test_loader))
    except StopIteration:
        print("No samples in test_loader to visualize encryption demo.")
        return

    model.eval()
    images_device = images.to(device)

    with torch.no_grad():
        # Forward pass to get binary hash code
        logits, continuous_hash, binary_hash = model(images_device, return_hash=True)

    # Take first sample
    img_tensor = images[0]  # (1, H, W)
    hash_vec = binary_hash[0].detach().cpu().numpy().astype(np.uint8)

    # Encrypt hash code
    encrypted_vec, hash_string, key = encrypt_template(hash_vec)

    # Prepare visualizations
    original_img = img_tensor.squeeze(0).cpu().numpy()  # (H, W)
    hash_img = _code_to_image_vector(hash_vec)
    encrypted_img = _code_to_image_vector(encrypted_vec)

    # Normalize hash images to [0,1] for display
    hash_img_disp = hash_img
    encrypted_img_disp = encrypted_img

    # Save individual images
    plt.imsave(os.path.join(save_dir, "demo_original_face.png"), original_img, cmap="gray")
    plt.imsave(os.path.join(save_dir, "demo_hash_code.png"), hash_img_disp, cmap="gray")
    plt.imsave(os.path.join(save_dir, "demo_encrypted_code.png"), encrypted_img_disp, cmap="gray")

    # Create combined figure
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))

    axes[0].imshow(original_img, cmap="gray")
    axes[0].set_title("Original Face")
    axes[0].axis("off")

    axes[1].imshow(hash_img_disp, cmap="gray")
    axes[1].set_title("Binary Hash Code")
    axes[1].axis("off")

    axes[2].imshow(encrypted_img_disp, cmap="gray")
    axes[2].set_title("Encrypted Code")
    axes[2].axis("off")

    plt.tight_layout()
    combined_path = os.path.join(save_dir, "demo_encryption_pipeline.png")
    plt.savefig(combined_path, dpi=200)
    plt.close(fig)

    print(f"Saved encryption visualization images to {save_dir}")


def load_and_evaluate(
    checkpoint_path: str,
    num_classes: int,
    test_loader: torch.utils.data.DataLoader,
    hash_bits: int = 256,
    device: torch.device = None,
    save_dir: str = "results"
) -> Dict:
    """
    Load model from checkpoint and evaluate.
    
    Args:
        checkpoint_path: Path to model checkpoint
        num_classes: Number of person classes
        test_loader: Test DataLoader
        hash_bits: Length of hash code
        device: Device to run evaluation on
        save_dir: Directory to save results
        
    Returns:
        Dictionary with all metrics
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Loading model from {checkpoint_path}...")
    
    # Create model
    model = create_model(num_classes=num_classes, hash_bits=hash_bits)
    
    # Load checkpoint
    checkpoint = load_checkpoint(checkpoint_path, model)
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Move to device
    model = model.to(device)
    
    # Evaluate
    metrics = evaluate_model(model, test_loader, device, save_dir)
    
    return metrics


if __name__ == "__main__":
    # This will be called from run_all.py
    pass

