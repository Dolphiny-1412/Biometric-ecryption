"""Fuzzy commitment (Juels-Wattenberg) over a BCH code.

Fixes the weakness of the original pipeline, where hashing quantized PCA
features gave a different key for every photo of the same person. Here the key
is random, bound to the face by public helper data, and recovered from any
sufficiently close photo.
"""
import hashlib
import os
import numpy as np
import galois


def binarize(features, mean, std, user_bits=None):
    """Sign of standardized PCA coefficients -> bit vector."""
    z = (np.asarray(features, dtype=float) - mean) / std
    bits = (z > 0).astype(np.uint8)
    return bits if user_bits is None else bits[user_bits]


class FuzzyCommitment:
    def __init__(self, n=255, k=131):
        self.bch = galois.BCH(n, k)
        self.n, self.k = n, k
        self.t = self.bch.t

    def enroll(self, bits):
        """bits: n-bit enrollment vector. Returns (helper, key_check, key)."""
        assert len(bits) == self.n
        secret = np.frombuffer(os.urandom(self.k // 8 + 1), np.uint8)
        msg_bits = np.unpackbits(secret)[: self.k]
        gf = galois.GF(2)
        cw = np.array(self.bch.encode(gf(msg_bits)), dtype=np.uint8)
        helper = cw ^ bits.astype(np.uint8)
        key = hashlib.sha256(msg_bits.tobytes()).digest()
        check = hashlib.sha256(b"check" + key).digest()
        return helper, check, key

    def recover(self, helper, check, bits):
        """Returns the key if the query is close enough, else None."""
        noisy = helper ^ bits.astype(np.uint8)
        gf = galois.GF(2)
        try:
            dec, nerr = self.bch.decode(gf(noisy), errors=True)
        except Exception:
            return None
        if nerr < 0:
            return None
        msg_bits = np.array(dec, dtype=np.uint8)
        key = hashlib.sha256(msg_bits.tobytes()).digest()
        if hashlib.sha256(b"check" + key).digest() != check:
            return None
        return key
