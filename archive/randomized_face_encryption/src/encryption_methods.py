"""
Randomized Multi-Method Feature Encryption
Implements Methods A, B, C, D, E
"""

import numpy as np
from scipy.fft import fft, ifft


def method_a_random_orthogonal_projection(f, rng):
    """
    Method A: Random Orthogonal Projection
    
    f_1 = R · f, where R ~ N(0, I)
    
    Args:
        f: Feature vector (numpy array, shape (d,))
        rng: SecureRandomGenerator instance
    
    Returns:
        numpy.ndarray: Encrypted feature vector
        dict: Parameters for logging
    """
    d = len(f)
    
    # Generate random projection matrix
    R = rng.random_matrix((d, d), distribution='normal')
    
    # Apply projection
    f_encrypted = R @ f
    
    params = {
        'method': 'A',
        'matrix_shape': (d, d),
        'matrix_norm': float(np.linalg.norm(R, 'fro')),
        'matrix_mean': float(np.mean(R)),
        'matrix_std': float(np.std(R))
    }
    
    return f_encrypted, params


def method_b_feature_shuffling(f, rng):
    """
    Method B: Feature Index Shuffling
    
    f_2 = π(f_1), where π is random permutation
    
    Args:
        f: Feature vector (numpy array, shape (d,))
        rng: SecureRandomGenerator instance
    
    Returns:
        numpy.ndarray: Encrypted feature vector
        dict: Parameters for logging
    """
    d = len(f)
    
    # Generate random permutation
    permutation = rng.random_permutation(d)
    
    # Apply permutation
    f_encrypted = f[permutation]
    
    params = {
        'method': 'B',
        'permutation_size': d,
        'first_10_indices': permutation[:10].tolist()
    }
    
    return f_encrypted, params


def method_c_frequency_masking(f, rng):
    """
    Method C: Frequency-Domain Masking
    
    F = FFT(f_2), F' = F ⊙ M, f_3 = IFFT(F')
    
    Args:
        f: Feature vector (numpy array, shape (d,))
        rng: SecureRandomGenerator instance
    
    Returns:
        numpy.ndarray: Encrypted feature vector
        dict: Parameters for logging
    """
    d = len(f)
    
    # Generate random mask probability
    p = rng.random_float(0.3, 0.7)
    
    # Generate random binary mask
    M = rng.random_binary_vector(d, p=p)
    
    # Transform to frequency domain
    F = fft(f)
    
    # Apply mask
    F_masked = F * M
    
    # Transform back to spatial domain
    f_encrypted = np.real(ifft(F_masked))
    
    params = {
        'method': 'C',
        'mask_probability': float(p),
        'mask_density': float(np.mean(M)),
        'mask_sum': int(np.sum(M))
    }
    
    return f_encrypted, params


def method_d_chaos_mapping(f, rng):
    """
    Method D: Non-Linear Chaos Mapping
    
    f_4 = sin(α · f_3³ + β)
    
    Args:
        f: Feature vector (numpy array, shape (d,))
        rng: SecureRandomGenerator instance
    
    Returns:
        numpy.ndarray: Encrypted feature vector
        dict: Parameters for logging
    """
    # Generate random chaos parameters
    alpha = rng.random_float(0.5, 2.0)
    beta = rng.random_float(-np.pi, np.pi)
    
    # Apply chaos mapping
    f_cubed = f ** 3
    f_encrypted = np.sin(alpha * f_cubed + beta)
    
    params = {
        'method': 'D',
        'alpha': float(alpha),
        'beta': float(beta)
    }
    
    return f_encrypted, params


def method_e_feature_mixing(f, rng):
    """
    Method E: Feature Mixing (Cross-Identity Style)
    
    Split into blocks and recombine with random permutation
    
    Args:
        f: Feature vector (numpy array, shape (d,))
        rng: SecureRandomGenerator instance
    
    Returns:
        numpy.ndarray: Encrypted feature vector
        dict: Parameters for logging
    """
    d = len(f)
    k = 4  # Number of blocks
    
    # Split into k blocks
    block_size = d // k
    blocks = []
    for i in range(k):
        start_idx = i * block_size
        end_idx = (i + 1) * block_size if i < k - 1 else d
        blocks.append(f[start_idx:end_idx])
    
    # Generate random block permutation
    block_permutation = rng.random_permutation(k)
    
    # Recombine blocks
    f_encrypted = np.concatenate([blocks[block_permutation[i]] for i in range(k)])
    
    params = {
        'method': 'E',
        'num_blocks': k,
        'block_size': block_size,
        'block_permutation': block_permutation.tolist()
    }
    
    return f_encrypted, params


def apply_randomized_encryption(f, rng, min_methods=4):
    """
    Apply randomly selected encryption methods.
    
    Args:
        f: Feature vector (numpy array, shape (d,))
        rng: SecureRandomGenerator instance
        min_methods: Minimum number of methods to apply (default: 4)
    
    Returns:
        numpy.ndarray: Encrypted feature vector
        dict: Complete encryption log
    """
    all_methods = {
        'A': method_a_random_orthogonal_projection,
        'B': method_b_feature_shuffling,
        'C': method_c_frequency_masking,
        'D': method_d_chaos_mapping,
        'E': method_e_feature_mixing
    }
    
    # Randomly select at least min_methods methods
    num_methods = rng.random_int(min_methods, len(all_methods) + 1)
    all_method_keys = list(all_methods.keys())
    selected_methods = []
    for _ in range(num_methods):
        method = rng.random_choice(all_method_keys)
        if method not in selected_methods:
            selected_methods.append(method)
    
    # If we need more methods, add remaining ones
    while len(selected_methods) < min_methods:
        remaining = [m for m in all_method_keys if m not in selected_methods]
        if remaining:
            selected_methods.append(rng.random_choice(remaining))
        else:
            break
    
    # Shuffle order
    rng.rng.shuffle(selected_methods)
    
    # Apply methods sequentially
    f_current = f.copy()
    encryption_log = {
        'selected_methods': selected_methods,
        'method_order': selected_methods.copy(),
        'method_params': {}
    }
    
    for method_id in selected_methods:
        method_func = all_methods[method_id]
        f_current, params = method_func(f_current, rng)
        encryption_log['method_params'][method_id] = params
    
    encryption_log['final_feature_norm'] = float(np.linalg.norm(f_current))
    encryption_log['final_feature_mean'] = float(np.mean(f_current))
    encryption_log['final_feature_std'] = float(np.std(f_current))
    
    return f_current, encryption_log

