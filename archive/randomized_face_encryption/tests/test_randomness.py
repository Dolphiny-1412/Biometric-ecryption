"""
Test Randomness: Verify different outputs on every execution
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.randomness import SecureRandomGenerator
from src.preprocessing import preprocess_image
from src.feature_extraction import extract_features, SimpleCNNFeatureExtractor
from src.encryption_methods import apply_randomized_encryption
from src.hash_generation import generate_hash, HashGenerator
from src.cancelable_encryption import encrypt_template
from src.face_like_generator import generate_face_like_image
from PIL import Image


def test_randomness():
    """Test that two executions produce different outputs."""
    print("="*70)
    print("RANDOMNESS VERIFICATION TEST")
    print("="*70)
    
    # Create a test image (random grayscale)
    test_image = np.random.rand(128, 128).astype(np.float32)
    
    print("\n📸 Running first encryption...")
    # First execution
    rng1 = SecureRandomGenerator()
    feature_extractor = SimpleCNNFeatureExtractor(output_dim=512)
    features1 = extract_features(test_image, model=feature_extractor, device='cpu')
    encrypted_features1, log1 = apply_randomized_encryption(features1, rng1, min_methods=4)
    hash_gen1 = HashGenerator(input_dim=len(encrypted_features1), hash_bits=256)
    continuous_hash1, binary_hash1 = generate_hash(encrypted_features1, model=hash_gen1, device='cpu')
    encrypted_template1, template_hash1, key1, params1 = encrypt_template(binary_hash1, rng1)
    face_like1, face_params1 = generate_face_like_image(test_image, rng1, device='cpu')
    
    print("\n📸 Running second encryption...")
    # Second execution
    rng2 = SecureRandomGenerator()
    features2 = extract_features(test_image, model=feature_extractor, device='cpu')
    encrypted_features2, log2 = apply_randomized_encryption(features2, rng2, min_methods=4)
    hash_gen2 = HashGenerator(input_dim=len(encrypted_features2), hash_bits=256)
    continuous_hash2, binary_hash2 = generate_hash(encrypted_features2, model=hash_gen2, device='cpu')
    encrypted_template2, template_hash2, key2, params2 = encrypt_template(binary_hash2, rng2)
    face_like2, face_params2 = generate_face_like_image(test_image, rng2, device='cpu')
    
    # Verify differences
    print("\n🔍 Verifying outputs are different...")
    
    # Check encrypted features
    features_diff = np.mean(np.abs(encrypted_features1 - encrypted_features2))
    print(f"   Encrypted features difference: {features_diff:.6f}")
    assert features_diff > 1e-6, "ERROR: Encrypted features are identical!"
    
    # Check binary hash
    hash_diff = np.sum(binary_hash1 != binary_hash2)
    print(f"   Binary hash bits different: {hash_diff}/{len(binary_hash1)}")
    assert hash_diff > 0, "ERROR: Binary hashes are identical!"
    
    # Check encrypted template
    template_diff = np.sum(encrypted_template1 != encrypted_template2)
    print(f"   Encrypted template bits different: {template_diff}/{len(encrypted_template1)}")
    assert template_diff > 0, "ERROR: Encrypted templates are identical!"
    
    # Check template hash
    print(f"   Template hash 1: {template_hash1[:32]}...")
    print(f"   Template hash 2: {template_hash2[:32]}...")
    assert template_hash1 != template_hash2, "ERROR: Template hashes are identical!"
    
    # Check face-like images
    face_diff = np.mean(np.abs(face_like1 - face_like2))
    print(f"   Face-like image difference: {face_diff:.6f}")
    assert face_diff > 0.1, "ERROR: Face-like images are too similar!"
    
    # Check encryption methods
    methods1 = set(log1['selected_methods'])
    methods2 = set(log2['selected_methods'])
    print(f"   Methods in run 1: {methods1}")
    print(f"   Methods in run 2: {methods2}")
    # Methods may be the same, but parameters should differ
    
    print("\n✅ RANDOMNESS TEST PASSED!")
    print("   All outputs are different between executions.")
    print("="*70)


if __name__ == "__main__":
    test_randomness()

