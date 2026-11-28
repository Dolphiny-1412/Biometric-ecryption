"""Final table on the TEST people (settings were chosen on the val people). Writes results_fuzzy_v3.json.
Usage: python run_final_v3.py [part]   part=ablation|sweep (run separately, each is a few minutes on CPU)."""
import sys, json, os
from evaluate_fuzzy_v3 import *
CACHE = os.environ.get("EMB_FILE", "lfw_emb_aligned.npz")
part = sys.argv[1] if len(sys.argv) > 1 else "ablation"
out = []
if part == "ablation":
    plan = [("mbf_al", 5, 0), ("r50_al", 5, 0), ("r50_al", 10, 0), ("r50_al", 10, 4)]
    cfgs = [(255, 87), (127, 64)]
    for key, ne, p in plan:
        E, y = load(key, CACHE); st, va, te = split_people(y)
        for n, k in cfgs:
            r = evaluate(E, y, te, st, n, k, n_enroll=ne, p=p); r.update(model=key, split="test"); out.append(r); print(r, flush=True)
else:
    E, y = load("r50_al", CACHE); st, va, te = split_people(y)
    for n, k in [(127, 50), (127, 64), (127, 78), (255, 87), (255, 107), (255, 131)]:
        r = evaluate(E, y, te, st, n, k, n_enroll=10, p=4); r.update(model="r50_al", split="test"); out.append(r); print(r, flush=True)
json.dump(out, open(f"results_fuzzy_v3_{part}.json", "w"), indent=2)
