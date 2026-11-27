"""Feature-space biometric encryption (cancelable templates).

This module implements a simple but academically-aligned cancelable
biometric scheme:

1. Extract a real-valued embedding vector e \in R^D.
2. Derive a user-specific random projection matrix R from a secret key.
3. Compute y = R e.
4. Quantize y to a binary template b \in {0, 1}^K via sign thresholding.
5. Optionally compute a cryptographic hash H(b) for secure storage.

Matching is performed in the **binary domain** (Hamming distance between
b vectors). The cryptographic hash is provided for completeness, but is
not used directly for distance computation, since hashes are
non-metric.
"""

import hashlib
import os
import random
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


@dataclass
class EncryptedTemplate:
    identity: str
    user_key: str
    binary_template: np.ndarray  # shape (K,), dtype=uint8
    crypto_hash: str            # hex digest of SHA-256 over binary template


def _key_to_seed(user_key: str) -> int:
    """Map an arbitrary user key string to an integer seed."""

    h = hashlib.sha256(user_key.encode("utf-8")).hexdigest()
    # Use first 8 hex digits as a 32-bit seed
    return int(h[:8], 16)


def generate_random_projection(
    dim_in: int,
    dim_out: int,
    user_key: str,
) -> np.ndarray:
    """Generate a user-specific random projection matrix.

    The matrix is deterministic given (dim_in, dim_out, user_key),
    which ensures that the same key always yields the same transform.
    """

    seed = _key_to_seed(user_key)
    rng = np.random.RandomState(seed)
    # Use a Gaussian random matrix, then L2-normalize rows for stability
    R = rng.randn(dim_out, dim_in).astype("float32")
    R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-8
    return R


def embedding_to_binary(
    embedding: np.ndarray,
    user_key: str,
    binary_length: int = 256,
) -> Tuple[np.ndarray, str]:
    """Encrypt a single embedding into a binary cancelable template.

    Parameters
    ----------
    embedding: np.ndarray
        Real-valued feature vector of shape (D,).
    user_key: str
        Secret user-specific key (revocable). Changing this key yields a
        different template even for the same embedding.
    binary_length: int
        Length K of the resulting binary template.

    Returns
    -------
    binary_template: np.ndarray
        Array of 0/1 with shape (K,), dtype=uint8.
    crypto_hash: str
        Hex digest of SHA-256(binary_template bytes).
    """

    embedding = embedding.astype("float32")
    dim_in = embedding.shape[0]
    dim_out = binary_length

    R = generate_random_projection(dim_in, dim_out, user_key)
    y = R @ embedding  # shape (K,)

    # Quantize via sign: >= 0 -> 1, < 0 -> 0
    binary = (y >= 0).astype("uint8")

    # Cryptographic hash of the binary template
    binary_bytes = binary.tobytes()
    crypto_hash = hashlib.sha256(binary_bytes).hexdigest()

    return binary, crypto_hash


def encrypt_embeddings_for_users(
    embeddings: np.ndarray,
    identities: np.ndarray,
    user_keys: Dict[str, str],
    binary_length: int = 256,
) -> Dict[Tuple[str, int], EncryptedTemplate]:
    """Encrypt embeddings for a set of users.

    Parameters
    ----------
    embeddings: np.ndarray
        Array of shape (N, D).
    identities: np.ndarray
        Array of N identity strings.
    user_keys: Dict[str, str]
        Mapping from identity -> user-specific secret key.
    binary_length: int
        Length of the binary template.

    Returns
    -------
    Dict[(identity, index), EncryptedTemplate]
        A mapping from (identity, sample_index_for_that_identity) to the
        corresponding encrypted template.
    """

    encrypted: Dict[Tuple[str, int], EncryptedTemplate] = {}

    # Keep per-identity counters so that each sample has an index
    counters: Dict[str, int] = {}

    for idx, (emb, ident) in enumerate(zip(embeddings, identities)):
        ident = str(ident)
        key = user_keys.setdefault(ident, f"key_{ident}")
        count = counters.get(ident, 0)
        counters[ident] = count + 1

        b, h = embedding_to_binary(emb, key, binary_length=binary_length)
        encrypted[(ident, count)] = EncryptedTemplate(
            identity=ident,
            user_key=key,
            binary_template=b,
            crypto_hash=h,
        )

    return encrypted


def hamming_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute normalized Hamming distance between two binary templates."""

    assert a.shape == b.shape, "Binary templates must have same shape"
    diff = np.not_equal(a, b).astype("float32")
    return float(diff.mean())
