"""
Biometric evaluation metrics: GAR, FAR, FRR, EER.
"""

import numpy as np
from typing import Tuple, List, Dict
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt


def hamming_distance(hash1: np.ndarray, hash2: np.ndarray) -> float:
    """
    Compute Hamming distance between two binary hash codes.
    
    Args:
        hash1: First hash code (hash_bits,)
        hash2: Second hash code (hash_bits,)
        
    Returns:
        Normalized Hamming distance [0, 1]
    """
    if len(hash1) != len(hash2):
        raise ValueError("Hash codes must have same length")
    
    # XOR to find differing bits
    diff = np.bitwise_xor(hash1.astype(np.uint8), hash2.astype(np.uint8))
    distance = np.sum(diff) / len(hash1)
    
    return distance


def compute_distances(
    hash_codes: np.ndarray,
    labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute pairwise distances and match/non-match labels.
    
    Args:
        hash_codes: Hash codes (N, hash_bits)
        labels: Person labels (N,)
        
    Returns:
        (distances, is_genuine) where:
        - distances: Array of Hamming distances
        - is_genuine: Boolean array (True for genuine pairs, False for impostor)
    """
    n = len(hash_codes)
    distances = []
    is_genuine = []
    
    # Compute all pairwise distances
    for i in range(n):
        for j in range(i + 1, n):
            dist = hamming_distance(hash_codes[i], hash_codes[j])
            distances.append(dist)
            is_genuine.append(labels[i] == labels[j])
    
    return np.array(distances), np.array(is_genuine)


def compute_far_frr(
    distances: np.ndarray,
    is_genuine: np.ndarray,
    threshold: float
) -> Tuple[float, float]:
    """
    Compute False Acceptance Rate (FAR) and False Rejection Rate (FRR).
    
    Args:
        distances: Array of Hamming distances
        is_genuine: Boolean array (True for genuine, False for impostor)
        threshold: Distance threshold
        
    Returns:
        (FAR, FRR)
    """
    # Genuine pairs (same person)
    genuine_distances = distances[is_genuine]
    # Impostor pairs (different person)
    impostor_distances = distances[~is_genuine]
    
    # FAR: impostor pairs accepted (distance <= threshold)
    if len(impostor_distances) > 0:
        far = np.sum(impostor_distances <= threshold) / len(impostor_distances)
    else:
        far = 0.0
    
    # FRR: genuine pairs rejected (distance > threshold)
    if len(genuine_distances) > 0:
        frr = np.sum(genuine_distances > threshold) / len(genuine_distances)
    else:
        frr = 0.0
    
    return far, frr


def compute_gar(frr: float) -> float:
    """
    Compute Genuine Acceptance Rate (GAR).
    
    GAR = 1 - FRR
    
    Args:
        frr: False Rejection Rate
        
    Returns:
        GAR value
    """
    return 1.0 - frr


def compute_eer(
    distances: np.ndarray,
    is_genuine: np.ndarray,
    num_thresholds: int = 1000
) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER).
    
    EER is the point where FAR = FRR.
    
    Args:
        distances: Array of Hamming distances
        is_genuine: Boolean array
        num_thresholds: Number of threshold values to test
        
    Returns:
        (EER, optimal_threshold)
    """
    min_dist = distances.min()
    max_dist = distances.max()
    thresholds = np.linspace(min_dist, max_dist, num_thresholds)
    
    min_diff = float('inf')
    eer = 0.0
    optimal_threshold = 0.0
    
    for threshold in thresholds:
        far, frr = compute_far_frr(distances, is_genuine, threshold)
        diff = abs(far - frr)
        
        if diff < min_diff:
            min_diff = diff
            eer = (far + frr) / 2.0  # EER is average of FAR and FRR at intersection
            optimal_threshold = threshold
    
    return eer, optimal_threshold


def compute_gar_at_far(
    distances: np.ndarray,
    is_genuine: np.ndarray,
    target_far: float = 0.01,
    num_thresholds: int = 1000
) -> Tuple[float, float]:
    """
    Compute GAR at a specific FAR value.
    
    Args:
        distances: Array of Hamming distances
        is_genuine: Boolean array
        target_far: Target FAR value (e.g., 0.01 for 1%)
        num_thresholds: Number of threshold values to test
        
    Returns:
        (GAR, threshold)
    """
    min_dist = distances.min()
    max_dist = distances.max()
    thresholds = np.linspace(min_dist, max_dist, num_thresholds)
    
    best_gar = 0.0
    best_threshold = 0.0
    
    for threshold in thresholds:
        far, frr = compute_far_frr(distances, is_genuine, threshold)
        
        if abs(far - target_far) < 0.001:  # Close to target FAR
            gar = compute_gar(frr)
            if gar > best_gar:
                best_gar = gar
                best_threshold = threshold
    
    return best_gar, best_threshold


def compute_all_metrics(
    hash_codes: np.ndarray,
    labels: np.ndarray
) -> Dict[str, float]:
    """
    Compute all biometric metrics.
    
    Args:
        hash_codes: Hash codes (N, hash_bits)
        labels: Person labels (N,)
        
    Returns:
        Dictionary with all metrics
    """
    print("Computing pairwise distances...")
    distances, is_genuine = compute_distances(hash_codes, labels)
    
    print(f"Total pairs: {len(distances)}")
    print(f"Genuine pairs: {np.sum(is_genuine)}")
    print(f"Impostor pairs: {np.sum(~is_genuine)}")
    
    # Compute EER
    print("Computing EER...")
    eer, optimal_threshold = compute_eer(distances, is_genuine)
    
    # Compute GAR at FAR=0.01
    print("Computing GAR@FAR=0.01...")
    gar_at_far_001, threshold_001 = compute_gar_at_far(distances, is_genuine, target_far=0.01)
    
    # Compute GAR at FAR=0.001
    print("Computing GAR@FAR=0.001...")
    gar_at_far_0001, threshold_0001 = compute_gar_at_far(distances, is_genuine, target_far=0.001)
    
    # Compute metrics at optimal threshold
    far_optimal, frr_optimal = compute_far_frr(distances, is_genuine, optimal_threshold)
    gar_optimal = compute_gar(frr_optimal)
    
    metrics = {
        'EER': eer,
        'optimal_threshold': optimal_threshold,
        'GAR_at_optimal': gar_optimal,
        'FAR_at_optimal': far_optimal,
        'FRR_at_optimal': frr_optimal,
        'GAR_at_FAR_0.01': gar_at_far_001,
        'threshold_at_FAR_0.01': threshold_001,
        'GAR_at_FAR_0.001': gar_at_far_0001,
        'threshold_at_FAR_0.001': threshold_0001
    }
    
    return metrics, distances, is_genuine


def plot_roc_curve(
    distances: np.ndarray,
    is_genuine: np.ndarray,
    save_path: str = "results/roc.png"
):
    """
    Plot ROC curve.
    
    Args:
        distances: Array of Hamming distances
        is_genuine: Boolean array
        save_path: Path to save plot
    """
    # For ROC, we need to convert distances to scores
    # Lower distance = higher similarity = higher score
    scores = 1.0 - distances  # Convert distance to similarity
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(is_genuine.astype(int), scores)
    roc_auc = auc(fpr, tpr)
    
    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FAR)')
    plt.ylabel('True Positive Rate (GAR)')
    plt.title('ROC Curve - Biometric Verification')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    # Save
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"ROC curve saved to {save_path}")
    plt.close()


if __name__ == "__main__":
    # Test metrics
    n = 100
    hash_bits = 256
    hash_codes = np.random.randint(0, 2, size=(n, hash_bits), dtype=np.uint8)
    labels = np.random.randint(0, 10, size=n)
    
    metrics, distances, is_genuine = compute_all_metrics(hash_codes, labels)
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

