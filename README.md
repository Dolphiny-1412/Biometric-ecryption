# Biometric key from a face photo (fuzzy commitment)

Research project on **biometric encryption**: a random secret key is locked with a person's face, then recreated from a *new* photo of the same person. Nothing about the key or the face is stored, only public helper data.

**Live demo (free Streamlit hosting, may need a click to wake up):** https://wifakey-biometric-key.streamlit.app/
**Portfolio write-up:** https://dolphiny-1412.github.io/projects.html

## Result (best configuration, `wifakey-v2/`)

| Item | Value |
|---|---|
| Face model | ResNet-50 ArcFace-style embedding (free pretrained InsightFace), SCRFD detection and 5-point alignment |
| Key layer | BCH(127, 64) fuzzy commitment, per-user most reliable bits, soft-decision retry |
| Enrollment | 10 photos per person |
| Test set | 21 held-out LFW people, 367 genuine and 1680 impostor attempts |
| Genuine success | **96.7%** (64-bit key) |
| False accepts | **0 of 1680** |

Key length against genuine success on the same test set: 50 bits 97.5%, 64 bits 96.7%, 87 bits 88.6%, 131 bits 66.2%. Raw numbers: `wifakey-v2/results_fuzzy_v3.json`. Enrollment and test photos are kept separate, and settings were chosen on a validation split, not on the test attempts.

### Limits, plainly
- A 64-bit key is the key length, **not** a security level. Face bits are correlated and the public helper data leaks some information.
- LFW is an easy, cooperative dataset, and the pretrained model may have seen some of its identities. Real-world accuracy would be lower.
- 21 test people is a small test. 0 false accepts in 1680 tries bounds the rate, it does not prove it is zero.
- Research demo only. Not a security product.

Before the pretrained model and alignment, the same project recovered 29-bit keys about 18% of the time.

## Run it

```bash
cd wifakey-v2/demo
pip install -r requirements.txt
streamlit run app.py
```

The demo has a one-click self test (uses stored embeddings of public LFW people, no photos), an enroll tab, and an unlock tab. The hosted copy runs on a free shared CPU, so repeated self tests can be throttled by the host.

Re-run the evaluation: `cd wifakey-v2 && python run_final_v3.py` (needs the embeddings `wifakey-v2/lfw_emb_aligned.npz`, included).

## Repository layout

| Path | What it is |
|---|---|
| `wifakey-v2/fuzzy/` | BCH fuzzy commitment code |
| `wifakey-v2/demo/` | Streamlit app and face engine |
| `wifakey-v2/results_fuzzy_v3.json` | Measured results behind the table above |
| `wifakey-v2/legacy_docs/` | Documents of the first classical (PCA) pipeline, which did not work. Kept for history |
| `src/`, `app.py`, `run_all.py`, `evaluate_model.py` | Experiment 1: Deep Feature Hashing baseline (see below) |
| `archive/` | Earlier prototypes, course documents, slides and the old DFH README |

## Experiment 1: Deep Feature Hashing baseline

A CNN maps a face to a 256-bit hash, protected with XOR and SHA3-512, following the 2024 paper "BioDeepHash". On 62 LFW identities it reaches **EER 9.35%**, **GAR 70.1% at FAR 1%** and **81.8% classification accuracy** (`evaluation_results.json`). The paper reports EER 2.5%, so this is a working baseline, not a replication. Codes of the same person still differ by a few bits, which is why the fuzzy-commitment layer above was built. Model weights (about 61 MB) are not in the repo. `results/` holds an earlier, weaker run (EER 33%) kept for history. Full notes: `archive/dfh_baseline/README_DFH.md`.

## Notes
- Requires OpenCV 4.x for the old Haar-based code (`opencv-python<5`).
- Built as a university research project by Youssof Ahmed.
