# Biometric Encryption: Feature-Space Face Template Protection

This project implements a **research-grade face biometric encryption pipeline** using **feature-space cancelable biometrics** and **image-style visualization of encrypted templates**, aligned with 2024–2025 academic practices.

## Overview

- **Biometric modality**: Face images (LFW as default dataset; DFW can be integrated if available).
- **Protection level**: Feature-space protection (embeddings), **not raw pixel encryption**.
- **Template type**: Cancelable biometric templates derived from deep face embeddings.
- **Visualization**: Binary encrypted templates rendered as **noise-like grayscale images**.

### Why Feature-Space Encryption?

Encrypting raw pixels destroys the structure needed for robust recognition and is not standard in biometric security research. Instead, we:

1. Extract a **compact, discriminative embedding** (512D) from a pretrained face encoder.
2. Apply a **user-specific, revocable transform** (random projection + quantization) in the feature space.
3. Produce **binary templates** suitable for Hamming-distance matching.
4. Optionally apply a **cryptographic hash** over the binary template for secure storage.

This matches the concept of **cancelable biometrics**, where templates can be revoked and re-issued by changing the transformation key.

## Pipeline Components

The implementation resides in `src/` and is orchestrated by `run_all.py`:

- `dataset.py`: Dataset loading and train/test split using LFW (or DFW if added).
- `preprocessing.py`: Face detection (MTCNN/OpenCV fallback), alignment, resizing to 128×128, and normalization; saves processed images to `data/processed/`.
- `model.py`: Deep face encoder (based on `facenet-pytorch` InceptionResnetV1) producing **512D embeddings**.
- `encryption.py`: Cancelable biometric scheme:
  - user-specific key generation (seeded random projections),
  - feature-space random projection,
  - quantization to binary hash,
  - optional SHA-256 hashing for secure storage.
- `visualization.py`: Converts binary templates to **image-like grids** (e.g., 16×16 or 32×32) and saves them into `results/encrypted_images/`.
- `evaluation.py`: Matching and biometric evaluation (Hamming distance, FAR, FRR, EER, ROC curve).

## Pipeline Execution

`run_all.py` executes the full pipeline end-to-end:

1. Load and split the dataset.
2. Preprocess and save face crops.
3. Extract deep embeddings for each processed image.
4. Generate **user-specific encrypted templates** in feature space.
5. Visualize encrypted templates as images.
6. Perform matching and compute:
   - False Accept Rate (FAR),
   - False Reject Rate (FRR),
   - Equal Error Rate (EER),
   - ROC curve.
7. Save results to:
   - `results/metrics.json`
   - `results/roc_curve.png`
   - `results/encrypted_images/*.png`

## Installation

```bash
cd biometric_encryption
python -m venv .venv
# On Windows
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Usage

From inside the `biometric_encryption` directory:

```bash
python run_all.py
```

This will:

- Download / prepare the face dataset (LFW by default).
- Preprocess and store aligned faces under `data/processed/`.
- Compute embeddings and encrypted templates.
- Save encrypted template images and evaluation metrics.

## Notes on Academic Correctness

- **No raw pixel encryption** is performed; only **deep feature vectors** are transformed.
- **Reproducibility**: Fixed random seeds are used for dataset splitting, key generation, and random projections.
- **Cancelable templates**: Changing the user-specific key regenerates a completely new protected template from the same biometric sample.
- **Irreversibility**: The combination of lossy deep embedding, random projection, and quantization makes inversion to the original face intractable in the standard threat model.

## Extending the Project

- Replace LFW with a controlled face dataset (e.g., DFW) by customizing `dataset.py`.
- Swap the face encoder with MobileFaceNet, ArcFace, or custom CNNs in `model.py`.
- Experiment with alternative cancelable schemes (e.g., Bloom filter based, block-permutation, or biohashing variants) inside `encryption.py`.
- Integrate a simple GUI demo on top of this pipeline for live enrollment and verification.

All core modules are documented with comments to make the code **report- and thesis-ready**.
