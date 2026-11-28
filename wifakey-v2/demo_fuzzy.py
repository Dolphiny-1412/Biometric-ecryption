"""Runnable demo: enroll a person from 3 photos, then try to recover the key from a new photo."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA
from fuzzy import FuzzyCommitment, binarize

d = fetch_olivetti_faces(data_home="skdata", shuffle=False)
X, y = d.data, d.target
tr = y < 20                                  # fit PCA on people 0-19 only
pca = PCA(n_components=127).fit(X[tr]); Z = pca.transform(X)
mean, std = Z[tr].mean(0), Z[tr].std(0)
fc = FuzzyCommitment(127, 22)
ok = tot = 0
for person in range(20, 40):
    idx = np.where(y == person)[0]
    helper, check, key = fc.enroll(binarize(Z[idx[:3]].mean(0), mean, std))
    for j in idx[3:]:
        tot += 1
        ok += fc.recover(helper, check, binarize(Z[j], mean, std)) == key
print(f"genuine photos that recovered the key: {ok}/{tot}  (22-bit key, expect a low rate: PCA bits are noisy)")
