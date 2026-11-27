"""
PCA-based Feature Extraction Module (Eigenfaces)
Implements Principal Component Analysis for face feature extraction.
Classical approach for dimensionality reduction in face recognition.
"""

import numpy as np
from sklearn.decomposition import PCA
from typing import List, Optional
import pickle


class PCAExtractor:
    """
    PCA-based feature extractor for face recognition (Eigenfaces method).
    Reduces dimensionality while preserving most variance in the data.
    """
    
    def __init__(self, n_components: int = 50):
        """
        Initialize PCA extractor.
        
        Args:
            n_components: Number of principal components to retain
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.mean_face = None
        self.eigenfaces = None
        self.is_fitted = False
        self.explained_variance_ratio_ = None
    
    def fit(self, images: List[np.ndarray]) -> 'PCAExtractor':
        """
        Fit PCA model on training images.
        
        Args:
            images: List of flattened face images (each as 1D array)
            
        Returns:
            Self for method chaining
        """
        # Convert list to numpy array
        X = np.array(images)
        
        # Ensure images are flattened
        if len(X.shape) > 2:
            n_samples = X.shape[0]
            X = X.reshape(n_samples, -1)
        
        # Fit PCA
        self.pca.fit(X)
        
        # Store mean face (average of all training faces)
        self.mean_face = self.pca.mean_.reshape(int(np.sqrt(len(self.pca.mean_))), -1)
        
        # Store eigenfaces (principal components)
        self.eigenfaces = self.pca.components_
        
        # Store explained variance ratio
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        
        self.is_fitted = True
        return self
    
    def transform(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Transform images to PCA feature space.
        
        Args:
            images: List of face images (can be 2D or flattened)
            
        Returns:
            Feature vectors as numpy array (n_samples, n_components)
        """
        if not self.is_fitted:
            raise ValueError("PCA model must be fitted before transformation")
        
        # Convert to numpy array
        X = np.array(images)
        
        # Flatten if needed
        if len(X.shape) > 2:
            n_samples = X.shape[0]
            X = X.reshape(n_samples, -1)
        
        # Transform to PCA space
        features = self.pca.transform(X)
        return features
    
    def transform_single(self, image: np.ndarray) -> np.ndarray:
        """
        Transform a single image to PCA feature space.
        
        Args:
            image: Single face image (2D or flattened)
            
        Returns:
            Feature vector as 1D numpy array
        """
        if not self.is_fitted:
            raise ValueError("PCA model must be fitted before transformation")
        
        # Flatten if needed
        if len(image.shape) > 1:
            image = image.flatten()
        
        # Reshape for single sample
        image = image.reshape(1, -1)
        
        # Transform
        features = self.pca.transform(image)
        return features.flatten()
    
    def get_eigenfaces(self, n_faces: int = 10) -> np.ndarray:
        """
        Get top eigenfaces for visualization.
        
        Args:
            n_faces: Number of eigenfaces to return
            
        Returns:
            Eigenfaces as numpy array
        """
        if not self.is_fitted:
            raise ValueError("PCA model must be fitted first")
        
        n_faces = min(n_faces, self.n_components)
        eigenfaces = self.eigenfaces[:n_faces]
        
        # Reshape to image dimensions
        img_size = int(np.sqrt(eigenfaces.shape[1]))
        eigenfaces_reshaped = eigenfaces.reshape(n_faces, img_size, img_size)
        
        return eigenfaces_reshaped
    
    def get_mean_face(self) -> np.ndarray:
        """
        Get the mean face (average of all training faces).
        
        Returns:
            Mean face as 2D numpy array
        """
        if not self.is_fitted:
            raise ValueError("PCA model must be fitted first")
        return self.mean_face
    
    def reconstruct(self, features: np.ndarray) -> np.ndarray:
        """
        Reconstruct face from PCA features.
        
        Args:
            features: Feature vector(s) in PCA space
            
        Returns:
            Reconstructed face image(s)
        """
        if not self.is_fitted:
            raise ValueError("PCA model must be fitted first")
        
        # Ensure 2D
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Reconstruct
        reconstructed = self.pca.inverse_transform(features)
        
        # Reshape to image dimensions
        img_size = int(np.sqrt(reconstructed.shape[1]))
        n_samples = reconstructed.shape[0]
        reconstructed = reconstructed.reshape(n_samples, img_size, img_size)
        
        return reconstructed[0] if n_samples == 1 else reconstructed
    
    def get_explained_variance(self) -> np.ndarray:
        """
        Get explained variance ratio for each component.
        
        Returns:
            Explained variance ratio array
        """
        if not self.is_fitted:
            raise ValueError("PCA model must be fitted first")
        return self.explained_variance_ratio_
    
    def save(self, filepath: str):
        """
        Save the PCA model to file.
        
        Args:
            filepath: Path to save the model
        """
        model_data = {
            'pca': self.pca,
            'mean_face': self.mean_face,
            'eigenfaces': self.eigenfaces,
            'n_components': self.n_components,
            'is_fitted': self.is_fitted,
            'explained_variance_ratio_': self.explained_variance_ratio_
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load(self, filepath: str) -> 'PCAExtractor':
        """
        Load PCA model from file.
        
        Args:
            filepath: Path to load the model from
            
        Returns:
            Self for method chaining
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.pca = model_data['pca']
        self.mean_face = model_data['mean_face']
        self.eigenfaces = model_data['eigenfaces']
        self.n_components = model_data['n_components']
        self.is_fitted = model_data['is_fitted']
        self.explained_variance_ratio_ = model_data.get('explained_variance_ratio_', None)
        
        return self


