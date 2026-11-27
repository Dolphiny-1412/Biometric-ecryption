"""
Encryption and Decryption Module
Implements AES encryption using biometric keys.
"""

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives import padding
import os
from typing import Union, Tuple


class AESEncryptor:
    """
    AES encryption/decryption using biometric keys.
    Supports AES-128, AES-192, and AES-256 based on key length.
    """
    
    def __init__(self, key: bytes):
        """
        Initialize encryptor with a key.
        
        Args:
            key: Encryption key (must be 16, 24, or 32 bytes for AES-128, AES-192, AES-256)
        """
        # Adjust key length to valid AES key sizes
        if len(key) not in [16, 24, 32]:
            if len(key) < 16:
                # Pad to 16 bytes (AES-128)
                key = key + b'\x00' * (16 - len(key))
            elif len(key) < 24:
                # Truncate to 16 bytes (AES-128)
                key = key[:16]
            elif len(key) < 32:
                # Truncate to 24 bytes (AES-192)
                key = key[:24]
            else:
                # Truncate to 32 bytes (AES-256)
                key = key[:32]
        
        self.key = key
        self.backend = default_backend()
        self.key_size = len(key)
    
    def encrypt(self, plaintext: Union[str, bytes]) -> Tuple[bytes, bytes]:
        """
        Encrypt plaintext using AES in CBC mode.
        
        Args:
            plaintext: Text or bytes to encrypt
            
        Returns:
            Tuple of (ciphertext, iv) where iv is the initialization vector
        """
        # Convert string to bytes if needed
        if isinstance(plaintext, str):
            plaintext = plaintext.encode('utf-8')
        
        # Generate random IV (16 bytes for AES)
        iv = os.urandom(16)
        
        # Create cipher
        cipher = Cipher(algorithms.AES(self.key), modes.CBC(iv), backend=self.backend)
        encryptor = cipher.encryptor()
        
        # Pad plaintext to block size (16 bytes for AES)
        padder = padding.PKCS7(128).padder()
        padded_data = padder.update(plaintext) + padder.finalize()
        
        # Encrypt
        ciphertext = encryptor.update(padded_data) + encryptor.finalize()
        
        return ciphertext, iv
    
    def decrypt(self, ciphertext: bytes, iv: bytes) -> bytes:
        """
        Decrypt ciphertext using AES in CBC mode.
        
        Args:
            ciphertext: Encrypted data
            iv: Initialization vector used for encryption
            
        Returns:
            Decrypted plaintext as bytes
        """
        # Create cipher
        cipher = Cipher(algorithms.AES(self.key), modes.CBC(iv), backend=self.backend)
        decryptor = cipher.decryptor()
        
        # Decrypt
        padded_plaintext = decryptor.update(ciphertext) + decryptor.finalize()
        
        # Unpad
        unpadder = padding.PKCS7(128).unpadder()
        plaintext = unpadder.update(padded_plaintext) + unpadder.finalize()
        
        return plaintext
    
    def encrypt_file(self, input_path: str, output_path: str):
        """
        Encrypt a file.
        
        Args:
            input_path: Path to input file
            output_path: Path to save encrypted file
        """
        with open(input_path, 'rb') as f:
            plaintext = f.read()
        
        ciphertext, iv = self.encrypt(plaintext)
        
        # Save ciphertext and IV (prepend IV to ciphertext)
        with open(output_path, 'wb') as f:
            f.write(iv + ciphertext)
    
    def decrypt_file(self, input_path: str, output_path: str):
        """
        Decrypt a file.
        
        Args:
            input_path: Path to encrypted file
            output_path: Path to save decrypted file
        """
        with open(input_path, 'rb') as f:
            data = f.read()
        
        # Extract IV and ciphertext
        iv = data[:16]
        ciphertext = data[16:]
        
        plaintext = self.decrypt(ciphertext, iv)
        
        with open(output_path, 'wb') as f:
            f.write(plaintext)
    
    def get_key_info(self) -> dict:
        """
        Get information about the encryption key.
        
        Returns:
            Dictionary with key information
        """
        return {
            'key_length': len(self.key),
            'key_size_bits': len(self.key) * 8,
            'aes_mode': f'AES-{len(self.key) * 8}'
        }


