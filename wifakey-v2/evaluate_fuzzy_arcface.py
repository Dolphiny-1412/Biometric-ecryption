"""Fuzzy-key evaluation with a pretrained ArcFace-style embedding on LFW.

embed_lfw.py -> lfw_emb.npz (512-d MobileFaceNet/ArcFace embeddings, 62 LFW people with >=20 photos, max 60 each).
Protocol: statistics (mean/std per dimension) come from 31 people who are NOT evaluated. The other 31 people
are enrolled from 5 photos (embedding averaged); every remaining photo of them is a genuine attempt. Impostor
attempts are the first 4 photos of every other test person against each template. Per user, the n most reliable bits
(large |z| relative to spread over the enrollment photos) are chosen; the index list is public helper data.
"""
import json, sys, warnings
import numpy as np
from fuzzy import FuzzyCommitment
warnings.filterwarnings("ignore")

def run(n, k, emb="lfw_emb.npz", seed=0, n_enroll=5):
    d = np.load(emb); E, y = d["E"], d["y"]
    rng = np.random.RandomState(seed); people = rng.permutation(y.max() + 1)
    train_p, test_p = people[: len(people) // 2], people[len(people) // 2:]
    tr = np.isin(y, train_p); mean, std = E[tr].mean(0), E[tr].std(0)
    Z = (E - mean) / std
    fc = FuzzyCommitment(n, k)
    T = {}
    for p in test_p:
        idx = np.where(y == p)[0]; enr, qry = idx[:n_enroll], idx[n_enroll:]
        c = Z[enr].mean(0); sp = Z[enr].std(0) + 0.05
        sel = np.sort(np.argsort(-np.abs(c) / sp)[:n])
        helper, check, key = fc.enroll((c[sel] > 0).astype(np.uint8))
        T[p] = (helper, check, key, qry, sel)
    go = gt = io = it = 0; gd, idd = [], []
    for p, (helper, check, key, qry, sel) in T.items():
        c = (Z[np.where(y == p)[0][:n_enroll]].mean(0)[sel] > 0)
        for i in qry:
            b = (Z[i][sel] > 0); gd.append(np.mean(b != c)); gt += 1
            go += fc.recover(helper, check, b.astype(np.uint8)) == key
        for q, (_, _, _, qq, _) in T.items():
            if q == p: continue
            for i in np.where(y == q)[0][:4]:
                b = (Z[i][sel] > 0); idd.append(np.mean(b != c)); it += 1
                io += fc.recover(helper, check, b.astype(np.uint8)) is not None
    return dict(n=n, k=k, t=fc.t, key_bits=k, GAR=go / gt, FAR=io / it, genuine_attempts=gt, impostor_attempts=it,
                mean_bit_err_genuine=float(np.mean(gd)), mean_bit_err_impostor=float(np.mean(idd)))

if __name__ == "__main__":
    out = []
    for n, k in [(255, 131), (255, 87), (255, 63), (255, 47), (255, 29), (255, 21), (127, 29), (127, 15)]:
        r = run(n, k); print(r); out.append(r)
    json.dump(out, open("results_fuzzy_arcface.json", "w"), indent=2)
