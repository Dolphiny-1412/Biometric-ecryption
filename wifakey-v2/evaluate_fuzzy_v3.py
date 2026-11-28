"""Fuzzy-key evaluation v3: aligned faces, two pretrained models, longer enrollment, soft-decision decoding.

People are split three ways with a fixed seed: 'stats' people give per-dimension mean/std and the global
dimension ranking, 'val' people are used to choose settings, 'test' people are used once for the final table.
Within each person, enrollment photos and attempt photos never overlap. Impostor attempts use the first 4 photos
of every other person in the same split.

Soft-decision (Chase-style) decoding: the query is decoded as-is; if that fails, the p least reliable query bits
(smallest |z|) are flipped in every combination (2^p patterns) and decoding is retried. The key is accepted only if
its hash matches the enrollment check value.
"""
import glob, itertools, json, sys, warnings
import numpy as np
from fuzzy import FuzzyCommitment
warnings.filterwarnings("ignore")

def load(key, cache="lfw_emb_aligned.npz"):
    d = np.load(cache); e = d[key].astype(np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True), d["y"]

def split_people(y, seed=0):
    p = np.random.RandomState(seed).permutation(y.max() + 1)
    return p[:20], p[20:41], p[41:]

def chase_recover(fc, helper, check, bits, rel, p):
    k = fc.recover(helper, check, bits)
    if k is not None or p == 0: return k
    order = np.argsort(rel)[:p]
    for r in range(1, p + 1):
        for comb in itertools.combinations(order, r):
            b = bits.copy(); b[list(comb)] ^= 1
            k = fc.recover(helper, check, b)
            if k is not None: return k
    return None

def evaluate(E, y, people, stats_people, n, k, n_enroll=5, p=0, top_dims=None, max_q=20, blocks=1):
    """blocks=B: B independent BCH(n,k) blocks over disjoint bits (rank-interleaved by reliability),
    total key = B*k bits; an attempt succeeds only if every block decodes."""
    tr = np.isin(y, stats_people); mean, std = E[tr].mean(0), E[tr].std(0) + 1e-9
    Z = (E - mean) / std
    dims = np.arange(E.shape[1])
    if top_dims:  # rank dimensions by between/within person variance on stats people only
        Zt, yt = Z[tr], y[tr]; gm = Zt.mean(0)
        within = np.zeros(Z.shape[1]); between = np.zeros(Z.shape[1])
        for q in stats_people:
            zq = Zt[yt == q]; within += ((zq - zq.mean(0)) ** 2).sum(0); between += len(zq) * (zq.mean(0) - gm) ** 2
        dims = np.sort(np.argsort(-between / (within + 1e-9))[:top_dims])
    Z = Z[:, dims]
    fc = FuzzyCommitment(n, k); T = {}
    for q in people:
        idx = np.where(y == q)[0]; enr, qry = idx[:n_enroll], idx[n_enroll:n_enroll + max_q]
        c = Z[enr].mean(0); sp = Z[enr].std(0) + 0.05
        rank = np.argsort(-np.abs(c) / sp)[: n * blocks]
        sels = [np.sort(rank[j::blocks]) for j in range(blocks)]
        enr_data = [fc.enroll((c[s_] > 0).astype(np.uint8)) for s_ in sels]
        T[q] = (enr_data, qry, sels, [(c[s_] > 0) for s_ in sels])
    def attempt(q, i):
        enr_data, _, sels, _ = T[q]
        for (helper, check, key), s_ in zip(enr_data, sels):
            b = (Z[i][s_] > 0).astype(np.uint8)
            if chase_recover(fc, helper, check, b, np.abs(Z[i][s_]), p) is None: return None
        return True
    go = gt = io = it = 0; gd = []
    for q, (enr_data, qry, sels, cbs) in T.items():
        for i in qry:
            gd.append(np.mean(np.concatenate([(Z[i][s_] > 0) != cb for s_, cb in zip(sels, cbs)]))); gt += 1
            go += attempt(q, i) is not None
        for q2 in T:
            if q2 == q: continue
            for i in np.where(y == q2)[0][:4]:
                it += 1; io += attempt(q, i) is not None
    return dict(n=n, k=k, t=fc.t, blocks=blocks, key_bits=k * blocks, n_enroll=n_enroll, chase_p=p, top_dims=top_dims,
                GAR=go / gt, FAR=io / it, genuine_attempts=gt, impostor_attempts=it, mean_bit_err_genuine=float(np.mean(gd)))
