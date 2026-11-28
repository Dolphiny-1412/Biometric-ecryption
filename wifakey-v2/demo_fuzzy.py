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
person = 25; idx = np.where(y == person)[0]
helper, check, key = fc.enroll(binarize(Z[idx[:3]].mean(0), mean, std))
print("enrolled key:", key.hex()[:16], "...")
for label, i in [("same person, photo %d" % j, idx[j]) for j in (3, 4, 5)] + [("different person", np.where(y == 30)[0][0])]:
    r = fc.recover(helper, check, binarize(Z[i], mean, std))
    print(f"{label:24s} ->", "KEY RECOVERED" if r == key else "no key")
