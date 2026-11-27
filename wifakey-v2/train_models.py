"""
Complete Training Pipeline
Trains both PCA and optional CNN models for face feature extraction.
"""

import numpy as np
from pathlib import Path
import argparse

from utils.dataset_preparation import DatasetPreparation
from feature_extraction.pca_model import PCAModel
from feature_extraction.cnn_model import CNNFeatureExtractor, FaceDataset
from torch.utils.data import DataLoader


def train_pca_model(dataset_name: str = 'orl', n_components: int = 50, 
                   train_ratio: float = 0.8, save_path: str = "models/pca_model.pkl"):
    """
    Train PCA model.
    
    Args:
        dataset_name: 'orl', 'lfw', or 'custom'
        n_components: Number of PCA components
        train_ratio: Training data ratio
        save_path: Path to save model
    """
    print("=" * 70)
    print("Training PCA Model")
    print("=" * 70)
    
    # Prepare dataset
    prep = DatasetPreparation()
    train_images, test_images, metadata = prep.get_train_test_split(
        dataset_name, train_ratio=train_ratio
    )
    
    # Extract images
    train_imgs = [img for _, img, _ in train_images]
    test_imgs = [img for _, img, _ in test_images]
    
    print(f"\nTraining on {len(train_imgs)} images")
    print(f"Testing on {len(test_imgs)} images")
    
    # Train PCA
    pca_model = PCAModel(n_components=n_components)
    pca_model.train_pca(train_imgs)
    
    # Extract test features
    print("\nExtracting test features...")
    test_features = pca_model.extract_features_batch(test_imgs)
    print(f"✓ Test features shape: {test_features.shape}")
    
    # Visualize eigenfaces
    print("\nVisualizing eigenfaces...")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    eigenface_path = str(Path(save_path).parent / "eigenfaces.png")
    pca_model.visualize_eigenfaces(n_faces=10, save_path=eigenface_path)
    
    # Save model
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    pca_model.save_pca_model(save_path)
    
    print(f"\n✓ PCA model saved to {save_path}")
    return pca_model


def train_cnn_model(dataset_name: str = 'orl', embedding_dim: int = 128,
                   train_ratio: float = 0.8, epochs: int = 20,
                   learning_rate: float = 0.001, save_path: str = "models/cnn_model.pth"):
    """
    Train CNN model.
    
    Args:
        dataset_name: 'orl', 'lfw', or 'custom'
        embedding_dim: Embedding dimension
        train_ratio: Training data ratio
        epochs: Number of training epochs
        learning_rate: Learning rate
        save_path: Path to save model
    """
    try:
        import torch
    except ImportError:
        print("PyTorch not installed. Install with: pip install torch")
        return None
    
    print("=" * 70)
    print("Training CNN Model")
    print("=" * 70)
    
    # Prepare dataset
    prep = DatasetPreparation()
    train_images, test_images, metadata = prep.get_train_test_split(
        dataset_name, train_ratio=train_ratio
    )
    
    # Extract images and create labels
    train_imgs = [img for _, img, _ in train_images]
    train_labels = [hash(subj_id) % 1000 for _, _, subj_id in train_images]
    
    test_imgs = [img for _, img, _ in test_images]
    
    print(f"\nTraining on {len(train_imgs)} images")
    print(f"Testing on {len(test_imgs)} images")
    
    # Create datasets
    train_dataset = FaceDataset(train_imgs, train_labels, augment=True)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # Train CNN
    cnn_extractor = CNNFeatureExtractor(embedding_dim=embedding_dim)
    cnn_extractor.train_model(train_loader, epochs=epochs, learning_rate=learning_rate)
    
    # Extract test features
    print("\nExtracting test features...")
    test_features = cnn_extractor.extract_embedding_batch(test_imgs)
    print(f"✓ Test features shape: {test_features.shape}")
    
    # Save model
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    cnn_extractor.save_model(save_path)
    
    print(f"\n✓ CNN model saved to {save_path}")
    return cnn_extractor


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train face feature extraction models')
    parser.add_argument('--dataset', type=str, default='orl', 
                       choices=['orl', 'lfw', 'custom'],
                       help='Dataset to use')
    parser.add_argument('--model', type=str, default='pca',
                       choices=['pca', 'cnn', 'both'],
                       help='Model to train')
    parser.add_argument('--n_components', type=int, default=50,
                       help='Number of PCA components')
    parser.add_argument('--embedding_dim', type=int, default=128,
                       help='CNN embedding dimension')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs (CNN)')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Training data ratio')
    
    args = parser.parse_args()
    
    # Train PCA
    if args.model in ['pca', 'both']:
        train_pca_model(
            dataset_name=args.dataset,
            n_components=args.n_components,
            train_ratio=args.train_ratio
        )
    
    # Train CNN
    if args.model in ['cnn', 'both']:
        train_cnn_model(
            dataset_name=args.dataset,
            embedding_dim=args.embedding_dim,
            train_ratio=args.train_ratio,
            epochs=args.epochs
        )
    
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()


