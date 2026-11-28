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


# ---- helpers used by the demo app ----
import itertools


def chase_recover(fc, helper, check, bits, rel, p=4):
    """Plain decode first; then flip the p least reliable bits in every combination and retry."""
    k = fc.recover(helper, check, bits)
    if k is not None or p == 0:
        return k
    order = np.argsort(rel)[:p]
    for r in range(1, p + 1):
        for comb in itertools.combinations(order, r):
            b = bits.copy(); b[list(comb)] ^= 1
            k = fc.recover(helper, check, b)
            if k is not None:
                return k
    return None


def enroll_embeddings(embs, mean, std, n=127, k=64):
    """embs: (m,512) unit-norm embeddings of one person. Returns (key bytes, public helper dict)."""
    fc = get_fc(n, k)
    z = (np.asarray(embs) - mean) / std
    c = z.mean(0); sp = z.std(0) + 0.05
    sel = np.sort(np.argsort(-np.abs(c) / sp)[:n])
    helper, check, key = fc.enroll((c[sel] > 0).astype(np.uint8))
    pub = dict(n=n, k=k, sel=sel.tolist(), helper=np.packbits(helper).tobytes().hex(), check=check.hex())
    return key, pub


_FC = {}


def get_fc(n, k):
    if (n, k) not in _FC:
        _FC[(n, k)] = FuzzyCommitment(n, k)
    return _FC[(n, k)]


def recover_embedding(emb, pub, mean, std, p=4):
    fc = get_fc(pub["n"], pub["k"])
    helper = np.unpackbits(np.frombuffer(bytes.fromhex(pub["helper"]), np.uint8))[: pub["n"]]
    sel = np.array(pub["sel"]); z = (np.asarray(emb) - mean) / std
    bits = (z[sel] > 0).astype(np.uint8)
    return chase_recover(fc, helper, bytes.fromhex(pub["check"]), bits, np.abs(z[sel]), p)
