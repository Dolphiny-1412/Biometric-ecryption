"""
Cancelable Biometric Encryption Module
XOR Encryption and SHA-512 Hashing
"""

import numpy as np
import hashlib
from .randomness import SecureRandomGenerator


def generate_xor_key(key_length=256, rng=None):
    """
    Generate random XOR key.
    
    Args:
        key_length: Length of key in bits
        rng: SecureRandomGenerator instance (if None, creates new)
    
    Returns:
        numpy.ndarray: Binary key, shape (key_length,)
    """
    if rng is None:
        rng = SecureRandomGenerator()
    
    key = rng.random_binary_vector(key_length)
    return key


def xor_encrypt(binary_hash, key, rng=None):
    """
    XOR encrypt binary hash with random key.
    
    c = h_b ⊕ k
    
    Args:
        binary_hash: Binary hash vector (numpy array, shape (n,))
        key: XOR key (numpy array, shape (n,))
        rng: SecureRandomGenerator instance (optional)
    
    Returns:
        numpy.ndarray: Encrypted template, shape (n,)
        dict: Encryption parameters
    """
    # Ensure same length
    min_len = min(len(binary_hash), len(key))
    encrypted = np.bitwise_xor(
        binary_hash[:min_len].astype(np.uint8),
        key[:min_len].astype(np.uint8)
    )
    
    # Pad if necessary
    if len(binary_hash) > len(key):
        encrypted = np.concatenate([encrypted, binary_hash[min_len:]])
    elif len(key) > len(binary_hash):
        encrypted = np.concatenate([encrypted, key[min_len:]])
    
    params = {
        'key_length': len(key),
        'key_hamming_weight': int(np.sum(key)),
        'encrypted_hamming_weight': int(np.sum(encrypted))
    }
    
    return encrypted, params


def sha512_hash(data):
    """
    Hash data using SHA-512.
    
    Args:
        data: Binary data (numpy array)
    
    Returns:
        str: Hexadecimal hash string (128 characters)
    """
    if isinstance(data, np.ndarray):
        data_bytes = data.tobytes()
    else:
        data_bytes = data
    
    hash_obj = hashlib.sha512(data_bytes)
    return hash_obj.hexdigest()


def encrypt_template(binary_hash, rng=None):
    """
    Complete template encryption: XOR + SHA-512.
    
    Args:
        binary_hash: Binary hash vector (numpy array)
        rng: SecureRandomGenerator instance (optional)
    
    Returns:
        encrypted_template: XOR-encrypted template (numpy array)
        template_hash: SHA-512 hash string
        key: XOR key used
        dict: Encryption parameters
    """
    if rng is None:
        rng = SecureRandomGenerator()
    
    # Generate key
    key = generate_xor_key(len(binary_hash), rng)
    
    # XOR encrypt
    encrypted_template, xor_params = xor_encrypt(binary_hash, key, rng)
    
    # SHA-512 hash
    template_hash = sha512_hash(encrypted_template)
    
    params = {
        **xor_params,
        'template_hash': template_hash,
        'template_hash_length': len(template_hash)
    }
    
    return encrypted_template, template_hash, key, params

