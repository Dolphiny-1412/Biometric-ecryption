"""
Biometric Key Generation Module
Converts PCA features into binary representations and generates cryptographic keys.
Inspired by WiFaKey paper's key generation approach.
"""

import numpy as np
from typing import Union
import hashlib


class BiometricKeyGenerator:
    """
    Generates cryptographic keys from biometric features (PCA coefficients).
    Implements quantization and binary conversion for key generation.
    """
    
    def __init__(self, quantization_bits: int = 8, key_length: int = 256):
        """
        Initialize key generator.
        
        Args:
            quantization_bits: Number of bits per feature for quantization
            key_length: Desired key length in bits (must be multiple of 8)
        """
        self.quantization_bits = quantization_bits
        self.key_length = key_length
        self.key_bytes = key_length // 8
        
        if key_length % 8 != 0:
            raise ValueError("Key length must be a multiple of 8")
    
    def quantize_features(self, features: np.ndarray, method: str = 'uniform') -> np.ndarray:
        """
        Quantize PCA features into discrete values.
        
        Args:
            features: PCA feature vector
            method: Quantization method
                - 'uniform': Uniform quantization
                - 'adaptive': Adaptive quantization using mean and std
                
        Returns:
            Quantized features as uint8 array
        """
        if method == 'uniform':
            # Uniform quantization: map features to [0, 2^bits - 1]
            min_val = features.min()
            max_val = features.max()
            
            if max_val == min_val:
                return np.zeros_like(features, dtype=np.uint8)
            
            # Normalize to [0, 1] then scale to [0, 2^bits - 1]
            normalized = (features - min_val) / (max_val - min_val)
            quantized = (normalized * (2**self.quantization_bits - 1)).astype(np.uint8)
            
        elif method == 'adaptive':
            # Adaptive quantization using z-score normalization
            mean = features.mean()
            std = features.std()
            
            if std == 0:
                return np.zeros_like(features, dtype=np.uint8)
            
            # Normalize using z-score
            normalized = (features - mean) / std
            # Map to [0, 1] assuming 3-sigma range
            normalized = (normalized + 3) / 6
            normalized = np.clip(normalized, 0, 1)
            # Quantize
            quantized = (normalized * (2**self.quantization_bits - 1)).astype(np.uint8)
        else:
            raise ValueError(f"Unknown quantization method: {method}")
        
        return quantized
    
    def features_to_binary(self, features: np.ndarray, method: str = 'uniform') -> np.ndarray:
        """
        Convert quantized features to binary representation.
        
        Args:
            features: PCA feature vector
            method: Quantization method
            
        Returns:
            Binary array (1D) of quantized features
        """
        quantized = self.quantize_features(features, method)
        
        # Convert to binary (each uint8 becomes 8 bits)
        binary = np.unpackbits(quantized)
        
        return binary
    
    def generate_key(self, features: np.ndarray, method: str = 'uniform',
                    use_hash: bool = True) -> bytes:
        """
        Generate cryptographic key from PCA features.
        
        Args:
            features: PCA feature vector
            method: Quantization method
            use_hash: If True, hash the binary key for fixed length and security
            
        Returns:
            Cryptographic key as bytes
        """
        # Convert features to binary
        binary = self.features_to_binary(features, method)
        
        if use_hash:
            # Use cryptographic hash for fixed-length key
            # Convert binary array to string for hashing
            binary_str = ''.join(map(str, binary.astype(int)))
            
            # Use SHA-256 for 256-bit keys, SHA-128 for 128-bit keys
            if self.key_length == 256:
                key = hashlib.sha256(binary_str.encode()).digest()
            elif self.key_length == 128:
                key = hashlib.sha256(binary_str.encode()).digest()[:16]  # First 128 bits
            else:
                # For other lengths, use SHA-256 and truncate/pad
                key = hashlib.sha256(binary_str.encode()).digest()
                if len(key) > self.key_bytes:
                    key = key[:self.key_bytes]
                elif len(key) < self.key_bytes:
                    # Pad with derived bytes
                    key = key + hashlib.sha256(key).digest()[:self.key_bytes - len(key)]
        else:
            # Use binary directly (may need padding/truncation)
            n_bits = len(binary)
            n_bytes = (n_bits + 7) // 8
            
            # Convert to bytes
            key = np.packbits(binary[:n_bytes * 8]).tobytes()
            
            # Adjust to desired length
            if len(key) > self.key_bytes:
                key = key[:self.key_bytes]
            elif len(key) < self.key_bytes:
                # Pad with zeros (or use key derivation)
                key = key + b'\x00' * (self.key_bytes - len(key))
        
        return key
    
    def generate_key_from_multiple(self, features_list: list, method: str = 'uniform') -> bytes:
        """
        Generate key from multiple feature vectors (for robustness).
        Useful when multiple images of the same person are available.
        
        Args:
            features_list: List of PCA feature vectors
            method: Quantization method
            
        Returns:
            Cryptographic key as bytes
        """
        # Combine all features
        combined_binary = []
        for features in features_list:
            binary = self.features_to_binary(features, method)
            combined_binary.append(binary)
        
        # Concatenate all binary arrays
        all_binary = np.concatenate(combined_binary)
        
        # Convert to string and hash
        binary_str = ''.join(map(str, all_binary.astype(int)))
        
        # Generate key using hash
        if self.key_length == 256:
            key = hashlib.sha256(binary_str.encode()).digest()
        elif self.key_length == 128:
            key = hashlib.sha256(binary_str.encode()).digest()[:16]
        else:
            key = hashlib.sha256(binary_str.encode()).digest()
            if len(key) > self.key_bytes:
                key = key[:self.key_bytes]
            elif len(key) < self.key_bytes:
                key = key + hashlib.sha256(key).digest()[:self.key_bytes - len(key)]
        
        return key
    
    def get_key_entropy(self, key: bytes) -> float:
        """
        Calculate entropy of the generated key.
        Higher entropy indicates better randomness.
        
        Args:
            key: Generated key
            
        Returns:
            Entropy value (bits)
        """
        # Count byte frequencies
        byte_counts = np.bincount(np.frombuffer(key, dtype=np.uint8), minlength=256)
        byte_counts = byte_counts[byte_counts > 0]  # Remove zeros
        
        # Calculate entropy
        probabilities = byte_counts / len(key)
        entropy = -np.sum(probabilities * np.log2(probabilities))
        
        return entropy


