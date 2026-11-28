"""Honest evaluation of key recovery on the ORL/Olivetti faces (40 people x 10 photos).

Protocol: PCA and bit statistics are fit on 20 people who are NOT evaluated.
The other 20 people are enrolled from 3 photos (averaged); the remaining 7
photos of each person are genuine attempts. Impostor attempts use every photo
of every other enrolled person against each template.
"""
import json, sys, warnings
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from fuzzy import FuzzyCommitment, binarize
warnings.filterwarnings("ignore")

def run(n, k, seed=0, n_enroll=3, select_bits=True):
    d = fetch_olivetti_faces(data_home="skdata", shuffle=False)
    X = d.data; y = d.target
    rng = np.random.RandomState(seed)
    people = rng.permutation(40)
    train_p, test_p = people[:20], people[20:]
    tr = np.isin(y, train_p)
    pca = PCA(n_components=tr.sum()-1, whiten=False, random_state=0).fit(X[tr])
    Z = pca.transform(X)
    mean = Z[tr].mean(0); std = Z[tr].std(0)
    fc = FuzzyCommitment(n, k)
    gen_ok = gen_tot = imp_ok = imp_tot = 0
    templates = {}
    for p in test_p:
        idx = np.where(y == p)[0]
        enr, qry = idx[:n_enroll], idx[n_enroll:]
        c = Z[enr].mean(0)
        zc = (c - mean) / std
        zs = ((Z[enr] - mean) / std).std(0) + 0.05
        sel = np.argsort(-np.abs(zc) / zs)[:n]
        sel.sort()
        helper, check, key = fc.enroll(binarize(c, mean, std, sel))
        templates[p] = (helper, check, key, qry, sel)
    for p, (helper, check, key, qry, sel) in templates.items():
        for i in qry:
            gen_tot += 1
            r = fc.recover(helper, check, binarize(Z[i], mean, std, sel))
            gen_ok += (r == key)
        for q in templates:
            if q == p: continue
            for i in np.where(y == q)[0]:
                imp_tot += 1
                r = fc.recover(helper, check, binarize(Z[i], mean, std, sel))
                imp_ok += (r is not None)
    # raw bit distances
    gd, idist = [], []
    for p, (helper, check, key, qry, sel) in templates.items():
        c = binarize(Z[np.where(y==p)[0][:n_enroll]].mean(0), mean, std, sel)
        for i in qry: gd.append(np.mean(c != binarize(Z[i], mean, std, sel)))
        for q in templates:
            if q != p:
                for i in np.where(y==q)[0]: idist.append(np.mean(c != binarize(Z[i], mean, std, sel)))
    return dict(n=n, k=k, t=fc.t, GAR=gen_ok/gen_tot, FAR=imp_ok/imp_tot,
                genuine_attempts=gen_tot, impostor_attempts=imp_tot,
                mean_bit_err_genuine=float(np.mean(gd)), mean_bit_err_impostor=float(np.mean(idist)))

if __name__ == "__main__":
    out = []
    for (n, k) in [(127,120),(127,106),(127,92),(127,78),(127,64),(127,50),(127,36),(127,29),(127,22)]:
        r = run(n, k); print(r); out.append(r)
    json.dump(out, open("results_fuzzy.json", "w"), indent=2)
