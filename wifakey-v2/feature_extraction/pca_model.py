"""
Enhanced PCA-based Feature Extraction Model
Compatible with ORL, LFW, and custom datasets.
"""

import numpy as np
from sklearn.decomposition import PCA
import pickle
from pathlib import Path
from typing import List, Optional, Tuple
import matplotlib.pyplot as plt


class PCAModel:
    """
    Enhanced PCA model for face feature extraction.
    Compatible with multiple datasets and optimized for key generation.
    """
    
    def __init__(self, n_components: int = 50):
        """
        Initialize PCA model.
        
        Args:
            n_components: Number of principal components
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.mean_face = None
        self.eigenfaces = None
        self.is_trained = False
        self.explained_variance_ratio_ = None
        self.image_shape = None
    
    def train_pca(self, training_images: List[np.ndarray], image_shape: Optional[Tuple[int, int]] = None) -> 'PCAModel':
        """
        Train PCA on training face images.
        
        Args:
            training_images: List of preprocessed face images (2D arrays)
            image_shape: Optional image shape (width, height). Auto-detected if None.
            
        Returns:
            Self for method chaining
        """
        # Convert to numpy array
        images_array = np.array(training_images)
        
        # Detect image shape
        if image_shape is None:
            if len(images_array.shape) == 3:
                h, w = images_array.shape[1], images_array.shape[2]
                self.image_shape = (w, h)
            else:
                raise ValueError("Cannot detect image shape from array")
        else:
            self.image_shape = image_shape
        
        # Flatten images
        n_samples = images_array.shape[0]
        images_flat = images_array.reshape(n_samples, -1)
        
        print(f"Training PCA on {n_samples} images...")
        print(f"  Image shape: {self.image_shape}")
        print(f"  Flattened size: {images_flat.shape[1]}")
        print(f"  Components: {self.n_components}")
        
        # Train PCA
        self.pca.fit(images_flat)
        
        # Store results
        self.mean_face = self.pca.mean_.reshape(self.image_shape[1], self.image_shape[0])
        self.eigenfaces = self.pca.components_
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        self.is_trained = True
        
        # Print statistics
        total_variance = self.explained_variance_ratio_.sum()
        print(f"[OK] PCA training complete")
        print(f"  Total variance explained: {total_variance:.2%}")
        print(f"  Mean variance per component: {total_variance / self.n_components:.4%}")
        
        return self
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract features from a single image.
        
        Args:
            image: Preprocessed face image (2D array)
            
        Returns:
            Feature vector (1D array of length n_components)
        """
        if not self.is_trained:
            raise ValueError("PCA model must be trained before feature extraction")
        
        # Flatten image
        if len(image.shape) == 2:
            image_flat = image.flatten()
        else:
            raise ValueError(f"Expected 2D image, got shape {image.shape}")
        
        # Reshape for single sample
        image_flat = image_flat.reshape(1, -1)
        
        # Transform
        features = self.pca.transform(image_flat)
        
        return features.flatten()
    
    def extract_features_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Extract features from multiple images.
        
        Args:
            images: List of preprocessed face images
            
        Returns:
            Feature matrix (n_samples, n_components)
        """
        if not self.is_trained:
            raise ValueError("PCA model must be trained before feature extraction")
        
        # Convert to array and flatten
        images_array = np.array(images)
        n_samples = images_array.shape[0]
        images_flat = images_array.reshape(n_samples, -1)
        
        # Transform
        features = self.pca.transform(images_flat)
        
        return features
    
    def get_eigenfaces(self, n_faces: int = 10) -> np.ndarray:
        """
        Get top eigenfaces for visualization.
        
        Args:
            n_faces: Number of eigenfaces to return
            
        Returns:
            Array of eigenfaces (n_faces, height, width)
        """
        if not self.is_trained:
            raise ValueError("PCA model must be trained first")
        
        n_faces = min(n_faces, self.n_components)
        eigenfaces = self.eigenfaces[:n_faces]
        
        # Reshape to image dimensions
        h, w = self.image_shape[1], self.image_shape[0]
        eigenfaces_reshaped = eigenfaces.reshape(n_faces, h, w)
        
        return eigenfaces_reshaped
    
    def get_mean_face(self) -> np.ndarray:
        """
        Get the mean face.
        
        Returns:
            Mean face as 2D array
        """
        if not self.is_trained:
            raise ValueError("PCA model must be trained first")
        return self.mean_face
    
    def visualize_eigenfaces(self, n_faces: int = 10, save_path: Optional[str] = None):
        """
        Visualize top eigenfaces.
        
        Args:
            n_faces: Number of eigenfaces to display
            save_path: Optional path to save figure
        """
        if not self.is_trained:
            raise ValueError("PCA model must be trained first")
        
        eigenfaces = self.get_eigenfaces(n_faces)
        mean_face = self.get_mean_face()
        
        # Create figure
        cols = 5
        rows = (n_faces + cols - 1) // cols + 1  # +1 for mean face
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        # Display mean face
        axes[0].imshow(mean_face, cmap='gray')
        axes[0].set_title('Mean Face', fontsize=10)
        axes[0].axis('off')
        
        # Display eigenfaces
        for i in range(n_faces):
            eigenface = eigenfaces[i]
            # Normalize for display
            eigenface = (eigenface - eigenface.min()) / (eigenface.max() - eigenface.min() + 1e-8)
            
            axes[i + 1].imshow(eigenface, cmap='gray')
            axes[i + 1].set_title(f'Eigenface {i+1}', fontsize=10)
            axes[i + 1].axis('off')
        
        # Hide unused subplots
        for i in range(n_faces + 1, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(f'Top {n_faces} Eigenfaces', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Eigenfaces saved to {save_path}")
        else:
            plt.show()
    
    def save_pca_model(self, path: str):
        """
        Save PCA model to file.
        
        Args:
            path: Path to save model
        """
        model_data = {
            'pca': self.pca,
            'mean_face': self.mean_face,
            'eigenfaces': self.eigenfaces,
            'n_components': self.n_components,
            'is_trained': self.is_trained,
            'explained_variance_ratio_': self.explained_variance_ratio_,
            'image_shape': self.image_shape
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"PCA model saved to {path}")
    
    def load_pca_model(self, path: str) -> 'PCAModel':
        """
        Load PCA model from file.
        
        Args:
            path: Path to load model from
            
        Returns:
            Self for method chaining
        """
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.pca = model_data['pca']
        self.mean_face = model_data['mean_face']
        self.eigenfaces = model_data['eigenfaces']
        self.n_components = model_data['n_components']
        self.is_trained = model_data['is_trained']
        self.explained_variance_ratio_ = model_data.get('explained_variance_ratio_', None)
        self.image_shape = model_data.get('image_shape', None)
        
        print(f"PCA model loaded from {path}")
        return self
    
    def get_explained_variance(self) -> np.ndarray:
        """
        Get explained variance ratio for each component.
        
        Returns:
            Array of explained variance ratios
        """
        if not self.is_trained:
            raise ValueError("PCA model must be trained first")
        return self.explained_variance_ratio_


def main():
    """Example usage of PCA model."""
    from utils.dataset_preparation import DatasetPreparation
    
    # Prepare dataset
    prep = DatasetPreparation()
    train_images, test_images, metadata = prep.get_train_test_split('orl', train_ratio=0.8)
    
    # Extract images and labels
    train_imgs = [img for _, img, _ in train_images]
    test_imgs = [img for _, img, _ in test_images]
    
    # Train PCA
    print("\n" + "=" * 60)
    print("Training PCA Model")
    print("=" * 60)
    pca_model = PCAModel(n_components=50)
    pca_model.train_pca(train_imgs)
    
    # Extract features
    print("\nExtracting features from test images...")
    test_features = pca_model.extract_features_batch(test_imgs)
    print(f"✓ Extracted features: {test_features.shape}")
    
    # Visualize eigenfaces
    print("\nVisualizing eigenfaces...")
    pca_model.visualize_eigenfaces(n_faces=10, save_path="eigenfaces.png")
    
    # Save model
    pca_model.save_pca_model("pca_model.pkl")
    
    print("\n✓ PCA model training complete!")


if __name__ == "__main__":
    main()

