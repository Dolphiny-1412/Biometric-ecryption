"""Evaluation utilities for encrypted biometric templates.

Implements genuine/impostor trials, FAR, FRR, EER, and ROC curve
computation in the encrypted (binary) template space.
"""

import json
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .encryption import EncryptedTemplate, hamming_distance


def build_genuine_impostor_scores(
    encrypted: Dict[Tuple[str, int], EncryptedTemplate]
) -> Tuple[List[float], List[float]]:
    """Construct genuine and impostor score lists from encrypted templates.

    We use 1 - distance as a similarity score, where distance is
    normalized Hamming distance.
    """

    keys = list(encrypted.keys())
    genuine_scores: List[float] = []
    impostor_scores: List[float] = []

    # Pre-group indices by identity
    by_id: Dict[str, List[Tuple[str, int]]] = {}
    for k in keys:
        ident, idx = k
        by_id.setdefault(ident, []).append(k)

    # Genuine pairs: within same identity, different samples
    for ident, ks in by_id.items():
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                a = encrypted[ks[i]].binary_template
                b = encrypted[ks[j]].binary_template
                d = hamming_distance(a, b)
                genuine_scores.append(1.0 - d)

    # Impostor pairs: across different identities (sampled for efficiency)
    idents = list(by_id.keys())
    for i in range(len(idents)):
        for j in range(i + 1, len(idents)):
            id_a = idents[i]
            id_b = idents[j]
            # Use at most first sample per identity to keep complexity low
            k_a = by_id[id_a][0]
            k_b = by_id[id_b][0]
            a = encrypted[k_a].binary_template
            b = encrypted[k_b].binary_template
            d = hamming_distance(a, b)
            impostor_scores.append(1.0 - d)

    return genuine_scores, impostor_scores


def compute_far_frr(
    genuine_scores: List[float],
    impostor_scores: List[float],
    thresholds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute False Accept Rate (FAR) and False Reject Rate (FRR)."""

    genuine = np.array(genuine_scores)
    impostor = np.array(impostor_scores)

    fars = []
    frrs = []

    for t in thresholds:
        # FAR: impostor accepted as genuine (score >= threshold)
        far = np.mean(impostor >= t) if len(impostor) > 0 else 0.0
        # FRR: genuine rejected (score < threshold)
        frr = np.mean(genuine < t) if len(genuine) > 0 else 0.0
        fars.append(far)
        frrs.append(frr)

    return np.array(fars), np.array(frrs)


def compute_eer(far: np.ndarray, frr: np.ndarray, thresholds: np.ndarray) -> Tuple[float, float]:
    """Compute Equal Error Rate (EER) and corresponding threshold."""

    diff = np.abs(far - frr)
    idx = int(np.argmin(diff))
    eer = float((far[idx] + frr[idx]) / 2.0)
    thr = float(thresholds[idx])
    return eer, thr


def plot_roc_curve(
    genuine_scores: List[float],
    impostor_scores: List[float],
    out_path: str,
) -> None:
    """Plot and save the ROC curve (FAR vs 1-FRR)."""

    thresholds = np.linspace(0.0, 1.0, 200)
    far, frr = compute_far_frr(genuine_scores, impostor_scores, thresholds)

    # ROC curve: x = FAR, y = 1 - FRR (genuine accept rate)
    gar = 1.0 - frr

    plt.figure(figsize=(6, 6))
    plt.plot(far, gar, label="ROC")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Accept Rate (FAR)")
    plt.ylabel("Genuine Accept Rate (1 - FRR)")
    plt.title("ROC Curve in Encrypted Template Space")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()


def evaluate_and_save(
    encrypted: Dict[Tuple[str, int], EncryptedTemplate],
    metrics_path: str,
    roc_path: str,
) -> None:
    """End-to-end evaluation + persistence of metrics and ROC curve."""

    genuine_scores, impostor_scores = build_genuine_impostor_scores(encrypted)
    thresholds = np.linspace(0.0, 1.0, 200)
    far, frr = compute_far_frr(genuine_scores, impostor_scores, thresholds)
    eer, eer_thr = compute_eer(far, frr, thresholds)

    # Save metrics
    metrics = {
        "num_genuine_pairs": len(genuine_scores),
        "num_impostor_pairs": len(impostor_scores),
        "eer": eer,
        "eer_threshold": eer_thr,
        "far_at_eer": float(np.interp(eer_thr, thresholds, far)),
        "frr_at_eer": float(np.interp(eer_thr, thresholds, frr)),
    }

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    # Save ROC curve
    plot_roc_curve(genuine_scores, impostor_scores, roc_path)
