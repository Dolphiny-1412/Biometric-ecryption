"""End-to-end driver for the biometric encryption pipeline.

Running:

    python run_all.py

executes the following stages:

1. Load LFW face dataset.
2. Preprocess images (detection, alignment, resize, normalization) and
   save to `data/processed/`.
3. Compute deep face embeddings using a pretrained encoder.
4. Encrypt embeddings into cancelable binary templates using a
   user-specific random projection scheme.
5. Visualize encrypted templates as noise-like images.
6. Perform matching and biometric evaluation (FAR, FRR, EER, ROC).
7. Save metrics to `results/metrics.json` and ROC curve to
   `results/roc_curve.png`.

This script is intentionally linear and heavily commented to be
report- and thesis-ready.
"""

import os
import random

import numpy as np

from src.dataset import FaceDatasetManager
from src.preprocessing import detect_and_align_faces
from src.model import load_encoder, compute_embeddings
from src.encryption import encrypt_embeddings_for_users
from src.visualization import save_encrypted_images
from src.evaluation import evaluate_and_save


# Reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
ENCRYPTED_IMG_DIR = os.path.join(RESULTS_DIR, "encrypted_images")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.json")
ROC_PATH = os.path.join(RESULTS_DIR, "roc_curve.png")


def main() -> None:
    # ------------------------------
    # 1. Load dataset
    # ------------------------------
    print("[1/7] Loading LFW dataset ...")
    ds = FaceDatasetManager(raw_dir=DATA_RAW_DIR, processed_dir=DATA_PROCESSED_DIR)
    images, labels = ds.load_lfw(min_faces_per_person=5)
    train_mask, test_mask = ds.train_test_split_by_identity(labels, test_size=0.3)

    # ------------------------------
    # 2. Preprocess and save images
    # ------------------------------
    print("[2/7] Preprocessing images (detection, alignment, resize) ...")
    processed = detect_and_align_faces(
        images=images,
        labels=labels,
        processed_dir=DATA_PROCESSED_DIR,
        train_mask=train_mask,
        device="cuda" if False else "cpu",  # use CPU by default for portability
    )

    # processed is a list of (image_path, split)
    image_paths = [p for p, _ in processed]
    identities = [os.path.basename(os.path.dirname(p)) for p in image_paths]

    # ------------------------------
    # 3. Load encoder and compute embeddings
    # ------------------------------
    print("[3/7] Loading face encoder and computing embeddings ...")
    encoder = load_encoder(MODELS_DIR)
    embeddings = compute_embeddings(encoder, image_paths=image_paths, batch_size=32)

    # ------------------------------
    # 4. Generate user-specific keys and encrypt embeddings
    # ------------------------------
    print("[4/7] Encrypting embeddings into cancelable templates ...")
    unique_identities = sorted(set(identities))
    user_keys = {ident: f"user_secret_{ident}" for ident in unique_identities}

    encrypted_templates = encrypt_embeddings_for_users(
        embeddings=embeddings,
        identities=np.array(identities),
        user_keys=user_keys,
        binary_length=256,
    )

    # ------------------------------
    # 5. Visualize encrypted templates as images
    # ------------------------------
    print("[5/7] Visualizing encrypted templates as images ...")
    save_encrypted_images(encrypted_templates, ENCRYPTED_IMG_DIR)

    # ------------------------------
    # 6. Evaluate matching in encrypted space
    # ------------------------------
    print("[6/7] Evaluating encrypted templates (FAR, FRR, EER, ROC) ...")
    evaluate_and_save(
        encrypted=encrypted_templates,
        metrics_path=METRICS_PATH,
        roc_path=ROC_PATH,
    )

    # ------------------------------
    # 7. Done
    # ------------------------------
    print("[7/7] Pipeline completed.")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"ROC curve saved to: {ROC_PATH}")
    print(f"Encrypted images saved to: {ENCRYPTED_IMG_DIR}")


if __name__ == "__main__":
    main()
