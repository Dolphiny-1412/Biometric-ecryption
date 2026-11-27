"""
Main Entry Point for Randomized Face Encryption System
Command-line interface
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import json
import os

from src.randomness import SecureRandomGenerator
from src.preprocessing import preprocess_image
from src.feature_extraction import extract_features, SimpleCNNFeatureExtractor
from src.encryption_methods import apply_randomized_encryption
from src.hash_generation import generate_hash, visualize_binary_hash, HashGenerator
from src.cancelable_encryption import encrypt_template
from src.face_like_generator import generate_face_like_image
from src.visualization import visualize_encryption_results


def encrypt_face_image(image_path, output_dir="output", device="cpu", hash_bits=256, min_methods=4):
    """
    Encrypt a face image using randomized multi-layer encryption.
    
    Args:
        image_path: Path to input image
        output_dir: Directory to save outputs
        device: Device to run on ('cpu' or 'cuda')
        hash_bits: Number of hash bits
        min_methods: Minimum number of encryption methods
    
    Returns:
        dict: Encryption results and parameters
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize random generator
    print("🔑 Initializing secure random generator...")
    rng = SecureRandomGenerator()
    seed_info = rng.get_seed_info()
    
    # Load and preprocess image
    print("📸 Loading and preprocessing image...")
    image = Image.open(image_path)
    image_array = np.array(image)
    preprocessed = preprocess_image(image_array, target_size=(128, 128))
    
    # Extract features
    print("🧠 Extracting CNN features...")
    feature_extractor = SimpleCNNFeatureExtractor(output_dim=512)
    features = extract_features(preprocessed, model=feature_extractor, device=device)
    print(f"   Extracted {len(features)}-dimensional feature vector")
    
    # Apply randomized encryption
    print("🔐 Applying randomized multi-layer encryption...")
    encrypted_features, encryption_log = apply_randomized_encryption(
        features, rng, min_methods=min_methods
    )
    print(f"   Applied methods: {', '.join(encryption_log['selected_methods'])}")
    
    # Generate hash
    print("🔢 Generating hash codes...")
    hash_generator = HashGenerator(input_dim=len(encrypted_features), hash_bits=hash_bits)
    continuous_hash, binary_hash = generate_hash(
        encrypted_features, model=hash_generator, device=device
    )
    print(f"   Generated {len(binary_hash)}-bit binary hash")
    
    # Encrypt template
    print("🔒 Encrypting biometric template...")
    encrypted_template, template_hash, xor_key, template_params = encrypt_template(
        binary_hash, rng
    )
    print(f"   Template hash: {template_hash[:32]}...")
    
    # Generate face-like image
    print("🎭 Generating face-like encrypted image...")
    face_like_image, face_like_params = generate_face_like_image(
        preprocessed, rng, device=device
    )
    print("   Face-like image generated")
    
    # Visualize outputs
    print("📊 Creating visualizations...")
    binary_hash_image = visualize_binary_hash(binary_hash, image_size=(16, 16))
    encrypted_template_image = visualize_binary_hash(encrypted_template, image_size=(16, 16))
    
    # Save visualization
    fig = visualize_encryption_results(
        preprocessed,
        binary_hash_image,
        encrypted_template_image,
        face_like_image
    )
    output_path = os.path.join(output_dir, "encryption_results.png")
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"   Saved visualization to {output_path}")
    
    # Save encryption log
    log_data = {
        'seed_info': {k: str(v) for k, v in seed_info.items()},
        'encryption_log': encryption_log,
        'template_params': template_params,
        'face_like_params': face_like_params,
        'hash_stats': {
            'continuous_hash_range': [float(np.min(continuous_hash)), float(np.max(continuous_hash))],
            'continuous_hash_mean': float(np.mean(continuous_hash)),
            'binary_hash_hamming_weight': int(np.sum(binary_hash)),
            'binary_hash_density': float(np.mean(binary_hash))
        }
    }
    log_path = os.path.join(output_dir, "encryption_log.json")
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"   Saved encryption log to {log_path}")
    
    # Print summary
    print("\n" + "="*70)
    print("ENCRYPTION COMPLETE")
    print("="*70)
    print(f"Input Image: {image_path}")
    print(f"Output Directory: {output_dir}")
    print(f"Methods Applied: {', '.join(encryption_log['selected_methods'])}")
    print(f"Template Hash: {template_hash}")
    print(f"Binary Hash Hamming Weight: {np.sum(binary_hash)}/{len(binary_hash)}")
    print("="*70)
    
    return {
        'original_image': preprocessed,
        'binary_hash_image': binary_hash_image,
        'encrypted_template_image': encrypted_template_image,
        'face_like_image': face_like_image,
        'seed_info': seed_info,
        'encryption_log': encryption_log,
        'template_params': template_params,
        'face_like_params': face_like_params,
        'continuous_hash': continuous_hash,
        'binary_hash': binary_hash,
        'template_hash': template_hash
    }


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Randomized Multi-Layer Face Encryption System"
    )
    parser.add_argument("image_path", type=str, help="Path to input face image")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to use")
    parser.add_argument("--hash-bits", type=int, default=256, help="Number of hash bits")
    parser.add_argument("--min-methods", type=int, default=4, help="Minimum encryption methods")
    
    args = parser.parse_args()
    
    # Encrypt image
    results = encrypt_face_image(
        args.image_path,
        output_dir=args.output_dir,
        device=args.device,
        hash_bits=args.hash_bits,
        min_methods=args.min_methods
    )
    
    print("\n✅ Encryption completed successfully!")


if __name__ == "__main__":
    main()

