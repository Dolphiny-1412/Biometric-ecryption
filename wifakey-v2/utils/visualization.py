"""
Visualization utilities for displaying faces, eigenfaces, and results.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Optional, Tuple


class Visualizer:
    """
    Visualization utilities for biometric system.
    """
    
    @staticmethod
    def display_image(image: np.ndarray, title: str = "Image", cmap: str = 'gray'):
        """
        Display a single image.
        
        Args:
            image: Image to display
            title: Plot title
            cmap: Colormap for grayscale images
        """
        plt.figure(figsize=(6, 6))
        plt.imshow(image, cmap=cmap)
        plt.title(title, fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def display_images(images: List[np.ndarray], titles: Optional[List[str]] = None,
                      cols: int = 4, figsize: Tuple[int, int] = (15, 4), cmap: str = 'gray'):
        """
        Display multiple images in a grid.
        
        Args:
            images: List of images to display
            titles: Optional list of titles
            cols: Number of columns in grid
            figsize: Figure size
            cmap: Colormap for grayscale images
        """
        n = len(images)
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        if rows == 1:
            axes = axes.reshape(1, -1) if n > 1 else [axes]
        axes = axes.flatten()
        
        for i in range(n):
            axes[i].imshow(images[i], cmap=cmap)
            if titles and i < len(titles):
                axes[i].set_title(titles[i], fontsize=10)
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(n, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def display_eigenfaces(eigenfaces: np.ndarray, n_faces: int = 10,
                          cols: int = 5, figsize: Tuple[int, int] = (15, 6)):
        """
        Display eigenfaces.
        
        Args:
            eigenfaces: Array of eigenfaces
            n_faces: Number of eigenfaces to display
            cols: Number of columns
            figsize: Figure size
        """
        n_faces = min(n_faces, len(eigenfaces))
        rows = (n_faces + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        if rows == 1:
            axes = axes.reshape(1, -1) if n_faces > 1 else [axes]
        axes = axes.flatten()
        
        for i in range(n_faces):
            # Normalize for display
            eigenface = eigenfaces[i]
            eigenface = (eigenface - eigenface.min()) / (eigenface.max() - eigenface.min() + 1e-8)
            
            axes[i].imshow(eigenface, cmap='gray')
            axes[i].set_title(f'Eigenface {i+1}', fontsize=10)
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(n_faces, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('Eigenfaces (Principal Components)', fontsize=16)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_roc_curve(genuine_scores: List[float], impostor_scores: List[float],
                      title: str = "ROC Curve"):
        """
        Plot ROC curve (FAR vs 1-FRR).
        
        Args:
            genuine_scores: List of genuine match distances
            impostor_scores: List of impostor match distances
            title: Plot title
        """
        thresholds = sorted(set(genuine_scores + impostor_scores))
        
        far_values = []
        tpr_values = []  # True Positive Rate = 1 - FRR
        
        for threshold in thresholds:
            far = sum(1 for s in impostor_scores if s <= threshold) / len(impostor_scores) if len(impostor_scores) > 0 else 0
            frr = sum(1 for s in genuine_scores if s > threshold) / len(genuine_scores) if len(genuine_scores) > 0 else 0
            far_values.append(far)
            tpr_values.append(1 - frr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(far_values, tpr_values, 'b-', linewidth=2, label='ROC Curve')
        plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
        plt.xlabel('False Acceptance Rate (FAR)', fontsize=12)
        plt.ylabel('True Acceptance Rate (1 - FRR)', fontsize=12)
        plt.title(title, fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_score_distribution(genuine_scores: List[float], impostor_scores: List[float],
                               threshold: Optional[float] = None, title: str = "Score Distribution"):
        """
        Plot distribution of genuine and impostor scores.
        
        Args:
            genuine_scores: List of genuine match distances
            impostor_scores: List of impostor match distances
            threshold: Optional threshold line
            title: Plot title
        """
        plt.figure(figsize=(10, 6))
        plt.hist(genuine_scores, bins=30, alpha=0.7, label='Genuine', color='green', density=True)
        plt.hist(impostor_scores, bins=30, alpha=0.7, label='Impostor', color='red', density=True)
        
        if threshold is not None:
            plt.axvline(x=threshold, color='black', linestyle='--', linewidth=2,
                       label=f'Threshold: {threshold:.3f}')
        
        plt.xlabel('Distance Score', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.title(title, fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_metrics(metrics: dict, title: str = "Performance Metrics"):
        """
        Plot performance metrics as bar chart.
        
        Args:
            metrics: Dictionary with metrics (FAR, FRR, accuracy, etc.)
            title: Plot title
        """
        metric_names = ['FAR', 'FRR', 'Accuracy', 'EER']
        metric_values = [
            metrics.get('FAR', 0),
            metrics.get('FRR', 0),
            metrics.get('accuracy', 0),
            metrics.get('EER', 0)
        ]
        
        colors = ['red', 'orange', 'green', 'blue']
        
        plt.figure(figsize=(8, 6))
        bars = plt.bar(metric_names, metric_values, color=colors, alpha=0.7)
        
        # Add value labels on bars
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.4f}',
                    ha='center', va='bottom', fontsize=10)
        
        plt.ylabel('Rate', fontsize=12)
        plt.title(title, fontsize=14)
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_explained_variance(explained_variance: np.ndarray, title: str = "Explained Variance"):
        """
        Plot explained variance ratio for PCA components.
        
        Args:
            explained_variance: Array of explained variance ratios
            title: Plot title
        """
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(explained_variance) + 1), explained_variance, 'bo-', linewidth=2)
        plt.xlabel('Principal Component', fontsize=12)
        plt.ylabel('Explained Variance Ratio', fontsize=12)
        plt.title(title, fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def save_image(image: np.ndarray, filepath: str, cmap: str = 'gray'):
        """
        Save image to file.
        
        Args:
            image: Image to save
            filepath: Output file path
            cmap: Colormap for grayscale images
        """
        plt.figure(figsize=(6, 6))
        plt.imshow(image, cmap=cmap)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(filepath, bbox_inches='tight', dpi=150)
        plt.close()


