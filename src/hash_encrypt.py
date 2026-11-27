"""
Biometric hash generation and encryption module.
Implements XOR encryption with SHA3-512 hashing for template protection.
"""

import torch
import numpy as np
from Crypto.Hash import SHA3_512
from typing import Tuple, List, Optional, Dict
import os
import json


def generate_secret_key(key_length: int = 256) -> np.ndarray:
    """
    Generate random secret key for XOR encryption.
    
    Args:
        key_length: Length of key in bits
        
    Returns:
        Binary key array (key_length,)
    """
    return np.random.randint(0, 2, size=key_length, dtype=np.uint8)


def xor_encrypt(hash_code: np.ndarray, key: np.ndarray) -> np.ndarray:
    """
    XOR encrypt binary hash code with secret key.
    
    Args:
        hash_code: Binary hash code (hash_bits,)
        key: Secret key (key_length,)
        
    Returns:
        Encrypted hash code
    """
    # Ensure same length
    min_len = min(len(hash_code), len(key))
    encrypted = np.bitwise_xor(
        hash_code[:min_len].astype(np.uint8),
        key[:min_len].astype(np.uint8)
    )
    
    # Pad if necessary
    if len(hash_code) > len(key):
        encrypted = np.concatenate([encrypted, hash_code[min_len:]])
    elif len(key) > len(hash_code):
        encrypted = np.concatenate([encrypted, key[min_len:]])
    
    return encrypted


def sha3_hash(data: np.ndarray) -> str:
    """
    Hash data using SHA3-512.
    
    Args:
        data: Binary data array
        
    Returns:
        Hexadecimal hash string
    """
    # Convert to bytes
    if data.dtype != np.uint8:
        data = data.astype(np.uint8)
    
    data_bytes = data.tobytes()
    
    # Compute SHA3-512 hash
    hash_obj = SHA3_512.new()
    hash_obj.update(data_bytes)
    
    return hash_obj.hexdigest()


def encrypt_template(hash_code: np.ndarray, key: Optional[np.ndarray] = None) -> Tuple[np.ndarray, str, np.ndarray]:
    """
    Encrypt biometric template.
    
    Steps:
    1. XOR with secret key
    2. Hash with SHA3-512
    
    Args:
        hash_code: Binary hash code (hash_bits,)
        key: Optional secret key. If None, generates new key.
        
    Returns:
        (encrypted_code, sha3_hash, key)
    """
    if key is None:
        key = generate_secret_key(len(hash_code))
    
    # XOR encryption
    encrypted = xor_encrypt(hash_code, key)
    
    # SHA3-512 hashing
    hash_string = sha3_hash(encrypted)
    
    return encrypted, hash_string, key


def verify_template(
    query_hash: np.ndarray,
    stored_hash_string: str,
    key: np.ndarray,
    threshold: float = 0.1
) -> Tuple[bool, float]:
    """
    Verify biometric template.
    
    Args:
        query_hash: Query hash code (hash_bits,)
        stored_hash_string: Stored SHA3-512 hash string
        key: Secret key used for encryption
        threshold: Hamming distance threshold (as fraction)
        
    Returns:
        (is_match, hamming_distance)
    """
    # Encrypt query hash
    encrypted_query, query_hash_string, _ = encrypt_template(query_hash, key)
    
    # Compare hash strings (exact match for encrypted templates)
    if query_hash_string == stored_hash_string:
        return True, 0.0
    
    # For verification, we can also compute Hamming distance on encrypted codes
    # Load stored encrypted code if available, or use hash comparison
    return False, 1.0


def generate_hash_codes(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate hash codes for all images in dataloader.
    
    Args:
        model: Trained DFH model
        dataloader: DataLoader with images
        device: Device to run inference on
        
    Returns:
        (hash_codes, labels) where hash_codes is (N, hash_bits) and labels is (N,)
    """
    model.eval()
    all_hashes = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            hash_codes = model.get_hash_code(images)
            
            all_hashes.append(hash_codes.cpu().numpy())
            all_labels.append(labels.numpy())
    
    hash_codes = np.vstack(all_hashes)
    labels = np.concatenate(all_labels)
    
    return hash_codes, labels


def save_encrypted_templates(
    hash_codes: np.ndarray,
    labels: np.ndarray,
    keys: Optional[np.ndarray] = None,
    save_dir: str = "results"
) -> Dict:
    """
    Encrypt and save all templates.
    
    Args:
        hash_codes: Hash codes (N, hash_bits)
        labels: Person labels (N,)
        keys: Optional keys for each template. If None, generates new keys.
        save_dir: Directory to save templates
        
    Returns:
        Dictionary with encrypted templates and metadata
    """
    os.makedirs(save_dir, exist_ok=True)
    
    templates = {}
    
    for i, (hash_code, label) in enumerate(zip(hash_codes, labels)):
        key = keys[i] if keys is not None else None
        encrypted, hash_string, key = encrypt_template(hash_code, key)
        
        templates[f"template_{i}"] = {
            "label": int(label),
            "encrypted_hash": hash_string,
            "key_length": len(key)
        }
    
    # Save templates
    template_file = os.path.join(save_dir, "encrypted_templates.json")
    with open(template_file, 'w') as f:
        json.dump(templates, f, indent=2)
    
    print(f"Saved {len(templates)} encrypted templates to {template_file}")
    
    return templates


if __name__ == "__main__":
    # Test encryption
    test_hash = np.random.randint(0, 2, size=256, dtype=np.uint8)
    key = generate_secret_key(256)
    
    encrypted, hash_string, key_used = encrypt_template(test_hash, key)
    
    print(f"Original hash length: {len(test_hash)}")
    print(f"Encrypted hash: {hash_string[:32]}...")
    print(f"Key length: {len(key_used)}")
    
    # Test verification
    is_match, dist = verify_template(test_hash, hash_string, key_used)
    print(f"Verification match: {is_match}, Distance: {dist}")

