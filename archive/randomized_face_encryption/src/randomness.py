"""
Randomness Management Module
Ensures true randomness and different outputs per execution
"""

import os
import time
import hashlib
import threading
import secrets
import numpy as np
import torch


class SecureRandomGenerator:
    """
    Cryptographically secure random number generator
    with multiple entropy sources to ensure different outputs per execution.
    """
    
    def __init__(self):
        """Initialize with multiple entropy sources."""
        self.master_seed = self._generate_master_seed()
        # SystemRandom doesn't take seed, it uses OS entropy
        self.rng = secrets.SystemRandom()
        # Use master seed for numpy RNG
        seed_int = self._seed_to_int(self.master_seed)
        self.np_rng = np.random.default_rng(seed_int)
        self.torch_rng = torch.Generator()
        self.torch_rng.manual_seed(seed_int)
        
    def _generate_master_seed(self):
        """
        Generate master seed from multiple entropy sources.
        
        Returns:
            bytes: 32-byte master seed
        """
        # OS entropy (32 bytes)
        os_seed = os.urandom(32)
        
        # Timestamp entropy
        timestamp = time.time()
        process_id = os.getpid()
        thread_id = threading.get_ident()
        timestamp_str = f"{timestamp}_{process_id}_{thread_id}"
        timestamp_seed = hashlib.sha256(timestamp_str.encode()).digest()
        
        # Combine entropy sources
        master_seed = bytes(a ^ b for a, b in zip(os_seed, timestamp_seed))
        
        return master_seed
    
    def _seed_to_int(self, seed_bytes):
        """Convert seed bytes to integer."""
        return int.from_bytes(seed_bytes[:8], byteorder='big')
    
    def get_seed_info(self):
        """Get seed information for logging."""
        return {
            'os_seed_hex': os.urandom(32).hex()[:64],  # Sample for display
            'timestamp': time.time(),
            'process_id': os.getpid(),
            'thread_id': threading.get_ident(),
            'master_seed_hex': self.master_seed.hex()[:64]
        }
    
    def random_int(self, low, high):
        """Generate random integer in [low, high)."""
        return self.rng.randint(low, high)
    
    def random_float(self, low, high):
        """Generate random float in [low, high)."""
        return self.rng.uniform(low, high)
    
    def random_choice(self, sequence):
        """Random choice from sequence."""
        return self.rng.choice(sequence)
    
    def random_permutation(self, n):
        """Generate random permutation of [0, 1, ..., n-1]."""
        indices = list(range(n))
        self.rng.shuffle(indices)
        return np.array(indices)
    
    def random_binary_vector(self, n, p=None):
        """Generate random binary vector of length n."""
        if p is None:
            p = self.random_float(0.3, 0.7)
        return (self.np_rng.random(n) < p).astype(np.uint8)
    
    def random_matrix(self, shape, distribution='normal'):
        """Generate random matrix."""
        if distribution == 'normal':
            return self.np_rng.normal(0, 1, shape).astype(np.float32)
        elif distribution == 'uniform':
            return self.np_rng.uniform(-1, 1, shape).astype(np.float32)
        else:
            raise ValueError(f"Unknown distribution: {distribution}")
    
    def verify_different_outputs(self, output1, output2):
        """
        Verify that two outputs are different.
        Raises error if outputs are identical (system failure).
        """
        if isinstance(output1, np.ndarray) and isinstance(output2, np.ndarray):
            if np.array_equal(output1, output2):
                raise RuntimeError("SYSTEM FAILURE: Two executions produced identical outputs!")
        elif output1 == output2:
            raise RuntimeError("SYSTEM FAILURE: Two executions produced identical outputs!")
        return True

