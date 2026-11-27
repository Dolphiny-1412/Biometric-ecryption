"""
Performance Evaluation Module
Calculates FAR (False Acceptance Rate), FRR (False Rejection Rate),
accuracy, and other biometric system metrics.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from sklearn.metrics import confusion_matrix


class PerformanceEvaluator:
    """
    Evaluates biometric system performance using various metrics.
    """
    
    def __init__(self, threshold: Optional[float] = None):
        """
        Initialize evaluator.
        
        Args:
            threshold: Distance threshold for matching. If None, will be determined automatically.
        """
        self.threshold = threshold
    
    def euclidean_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate Euclidean distance between two feature vectors.
        
        Args:
            vec1: First feature vector
            vec2: Second feature vector
            
        Returns:
            Euclidean distance
        """
        return np.linalg.norm(vec1 - vec2)
    
    def hamming_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate Hamming distance between two binary vectors.
        Returns normalized distance (0 to 1).
        
        Args:
            vec1: First binary vector
            vec2: Second binary vector
            
        Returns:
            Normalized Hamming distance [0, 1]
        """
        if vec1.shape != vec2.shape:
            raise ValueError("Vectors must have the same shape")
        
        # Convert to binary if needed
        if vec1.dtype != bool:
            vec1 = vec1 > 0
        if vec2.dtype != bool:
            vec2 = vec2 > 0
        
        # Calculate Hamming distance (normalized)
        distance = np.sum(vec1 != vec2) / len(vec1)
        return distance
    
    def cosine_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine distance between two feature vectors.
        
        Args:
            vec1: First feature vector
            vec2: Second feature vector
            
        Returns:
            Cosine distance (1 - cosine similarity)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 1.0
        
        cosine_similarity = dot_product / (norm1 * norm2)
        return 1 - cosine_similarity
    
    def match(self, feature1: np.ndarray, feature2: np.ndarray,
             distance_metric: str = 'euclidean', threshold: Optional[float] = None) -> bool:
        """
        Check if two features match based on distance threshold.
        
        Args:
            feature1: First feature vector
            feature2: Second feature vector
            distance_metric: 'euclidean', 'hamming', or 'cosine'
            threshold: Distance threshold. If None, uses self.threshold
            
        Returns:
            True if features match, False otherwise
        """
        if threshold is None:
            threshold = self.threshold
            if threshold is None:
                raise ValueError("Threshold must be specified")
        
        if distance_metric == 'euclidean':
            distance = self.euclidean_distance(feature1, feature2)
        elif distance_metric == 'hamming':
            distance = self.hamming_distance(feature1, feature2)
        elif distance_metric == 'cosine':
            distance = self.cosine_distance(feature1, feature2)
        else:
            raise ValueError(f"Unknown distance metric: {distance_metric}")
        
        return distance <= threshold
    
    def find_optimal_threshold(self, genuine_scores: List[float],
                              impostor_scores: List[float],
                              target_far: float = 0.01) -> float:
        """
        Find optimal threshold based on FAR/FRR trade-off.
        
        Args:
            genuine_scores: List of distances for genuine matches
            impostor_scores: List of distances for impostor matches
            target_far: Target False Acceptance Rate
            
        Returns:
            Optimal threshold
        """
        all_scores = sorted(set(genuine_scores + impostor_scores))
        
        best_threshold = None
        min_error = float('inf')
        
        for threshold in all_scores:
            # Calculate FAR and FRR at this threshold
            far = sum(1 for score in impostor_scores if score <= threshold) / len(impostor_scores) if len(impostor_scores) > 0 else 0
            frr = sum(1 for score in genuine_scores if score > threshold) / len(genuine_scores) if len(genuine_scores) > 0 else 0
            
            # Find threshold closest to target FAR
            if abs(far - target_far) < min_error:
                min_error = abs(far - target_far)
                best_threshold = threshold
        
        return best_threshold if best_threshold is not None else np.median(all_scores)
    
    def calculate_metrics(self, genuine_scores: List[float],
                         impostor_scores: List[float],
                         threshold: Optional[float] = None) -> Dict[str, float]:
        """
        Calculate FAR, FRR, accuracy, and EER.
        
        Args:
            genuine_scores: List of distances for genuine matches
            impostor_scores: List of distances for impostor matches
            threshold: Distance threshold. If None, uses self.threshold or finds optimal
            
        Returns:
            Dictionary with performance metrics
        """
        if threshold is None:
            if self.threshold is None:
                # Find optimal threshold (EER point)
                threshold = self.find_optimal_threshold(genuine_scores, impostor_scores, target_far=0.01)
            else:
                threshold = self.threshold
        
        # Calculate FAR (False Acceptance Rate)
        # FAR = Number of impostors accepted / Total impostors
        false_acceptances = sum(1 for score in impostor_scores if score <= threshold)
        far = false_acceptances / len(impostor_scores) if len(impostor_scores) > 0 else 0.0
        
        # Calculate FRR (False Rejection Rate)
        # FRR = Number of genuine rejected / Total genuine
        false_rejections = sum(1 for score in genuine_scores if score > threshold)
        frr = false_rejections / len(genuine_scores) if len(genuine_scores) > 0 else 0.0
        
        # Calculate accuracy
        total = len(genuine_scores) + len(impostor_scores)
        correct = (len(genuine_scores) - false_rejections) + (len(impostor_scores) - false_acceptances)
        accuracy = correct / total if total > 0 else 0.0
        
        # Calculate EER (Equal Error Rate) - point where FAR = FRR
        eer = None
        all_scores = sorted(set(genuine_scores + impostor_scores))
        min_diff = float('inf')
        
        for t in all_scores:
            far_t = sum(1 for s in impostor_scores if s <= t) / len(impostor_scores) if len(impostor_scores) > 0 else 0
            frr_t = sum(1 for s in genuine_scores if s > t) / len(genuine_scores) if len(genuine_scores) > 0 else 0
            diff = abs(far_t - frr_t)
            if diff < min_diff:
                min_diff = diff
                eer = (far_t + frr_t) / 2
        
        if eer is None:
            eer = (far + frr) / 2
        
        return {
            'threshold': threshold,
            'FAR': far,
            'FRR': frr,
            'accuracy': accuracy,
            'EER': eer,
            'false_acceptances': false_acceptances,
            'false_rejections': false_rejections,
            'total_genuine': len(genuine_scores),
            'total_impostor': len(impostor_scores)
        }
    
    def evaluate_system(self, genuine_pairs: List[Tuple[np.ndarray, np.ndarray]],
                       impostor_pairs: List[Tuple[np.ndarray, np.ndarray]],
                       distance_metric: str = 'euclidean',
                       threshold: Optional[float] = None) -> Dict[str, float]:
        """
        Evaluate entire system performance.
        
        Args:
            genuine_pairs: List of (feature1, feature2) tuples for genuine matches
            impostor_pairs: List of (feature1, feature2) tuples for impostor matches
            distance_metric: 'euclidean', 'hamming', or 'cosine'
            threshold: Distance threshold
            
        Returns:
            Dictionary with performance metrics
        """
        # Calculate distances for genuine pairs
        genuine_scores = []
        for feat1, feat2 in genuine_pairs:
            if distance_metric == 'euclidean':
                dist = self.euclidean_distance(feat1, feat2)
            elif distance_metric == 'hamming':
                dist = self.hamming_distance(feat1, feat2)
            elif distance_metric == 'cosine':
                dist = self.cosine_distance(feat1, feat2)
            else:
                raise ValueError(f"Unknown distance metric: {distance_metric}")
            genuine_scores.append(dist)
        
        # Calculate distances for impostor pairs
        impostor_scores = []
        for feat1, feat2 in impostor_pairs:
            if distance_metric == 'euclidean':
                dist = self.euclidean_distance(feat1, feat2)
            elif distance_metric == 'hamming':
                dist = self.hamming_distance(feat1, feat2)
            elif distance_metric == 'cosine':
                dist = self.cosine_distance(feat1, feat2)
            else:
                raise ValueError(f"Unknown distance metric: {distance_metric}")
            impostor_scores.append(dist)
        
        # Calculate metrics
        return self.calculate_metrics(genuine_scores, impostor_scores, threshold)


