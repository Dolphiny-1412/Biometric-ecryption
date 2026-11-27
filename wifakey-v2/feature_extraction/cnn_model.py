"""
Optional Lightweight CNN Model for Face Feature Extraction
PyTorch implementation for comparison with PCA.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional
import torchvision.transforms as transforms
from pathlib import Path


class FaceDataset(Dataset):
    """Dataset class for face images."""
    
    def __init__(self, images: List[np.ndarray], labels: Optional[List[int]] = None, 
                 augment: bool = False):
        """
        Initialize dataset.
        
        Args:
            images: List of preprocessed face images
            labels: Optional labels for training
            augment: Whether to apply data augmentation
        """
        self.images = images
        self.labels = labels if labels is not None else [0] * len(images)
        self.augment = augment
        
        # Data augmentation transforms
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
        ]) if augment else transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
        ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        # Convert numpy to PIL and apply transforms
        image = (image * 255).astype(np.uint8)
        image = self.transform(image)
        
        return image, label


class LightweightCNN(nn.Module):
    """
    Lightweight CNN for face feature extraction.
    Outputs 128-dimensional embedding suitable for key generation.
    """
    
    def __init__(self, embedding_dim: int = 128):
        """
        Initialize CNN model.
        
        Args:
            embedding_dim: Dimension of output embedding
        """
        super(LightweightCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 112x112 -> 56x56
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 56x56 -> 28x28
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 28x28 -> 14x14
        )
        
        # Flatten and dense layers
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 14 * 14, 512)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, embedding_dim)
    
    def forward(self, x):
        """Forward pass."""
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        # L2 normalize embeddings
        x = nn.functional.normalize(x, p=2, dim=1)
        
        return x


class CNNFeatureExtractor:
    """
    Wrapper class for CNN feature extraction.
    """
    
    def __init__(self, embedding_dim: int = 128, device: Optional[str] = None):
        """
        Initialize CNN feature extractor.
        
        Args:
            embedding_dim: Dimension of output embedding
            device: 'cuda' or 'cpu'. Auto-detected if None.
        """
        self.embedding_dim = embedding_dim
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = LightweightCNN(embedding_dim=embedding_dim).to(self.device)
        self.is_trained = False
    
    def train_model(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None,
                   epochs: int = 20, learning_rate: float = 0.001) -> 'CNNFeatureExtractor':
        """
        Train the CNN model.
        
        Args:
            train_loader: Training data loader
            val_loader: Optional validation data loader
            epochs: Number of training epochs
            learning_rate: Learning rate
            
        Returns:
            Self for method chaining
        """
        # Loss and optimizer
        criterion = nn.TripletMarginLoss(margin=1.0)  # For learning embeddings
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        
        print(f"Training CNN on {self.device}...")
        print(f"  Embedding dimension: {self.embedding_dim}")
        print(f"  Epochs: {epochs}")
        print(f"  Learning rate: {learning_rate}")
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            
            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                
                # For triplet loss, we need triplets
                # Simplified: use contrastive loss instead
                embeddings = self.model(images)
                
                # Simple contrastive loss (can be improved)
                # For now, use a placeholder - in practice, you'd need proper pairs
                loss = torch.mean(embeddings ** 2)  # Placeholder
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            if val_loader:
                self.model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for images, labels in val_loader:
                        images = images.to(self.device)
                        embeddings = self.model(images)
                        loss = torch.mean(embeddings ** 2)
                        val_loss += loss.item()
                val_loss /= len(val_loader)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    # Save best model
                
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}")
            
            scheduler.step()
        
        self.is_trained = True
        print("✓ CNN training complete!")
        
        return self
    
    def extract_embedding(self, image: np.ndarray) -> np.ndarray:
        """
        Extract embedding from a single image.
        
        Args:
            image: Preprocessed face image (2D array, normalized [0,1])
            
        Returns:
            Feature embedding (1D array)
        """
        if not self.is_trained:
            raise ValueError("CNN model must be trained before feature extraction")
        
        self.model.eval()
        
        # Convert to tensor
        if len(image.shape) == 2:
            image = np.expand_dims(image, 0)  # Add channel dimension
        
        image_tensor = torch.FloatTensor(image).unsqueeze(0).to(self.device)
        
        # Extract embedding
        with torch.no_grad():
            embedding = self.model(image_tensor)
        
        return embedding.cpu().numpy().flatten()
    
    def extract_embedding_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Extract embeddings from multiple images.
        
        Args:
            images: List of preprocessed face images
            
        Returns:
            Feature matrix (n_samples, embedding_dim)
        """
        if not self.is_trained:
            raise ValueError("CNN model must be trained before feature extraction")
        
        self.model.eval()
        
        # Convert to tensor
        images_array = np.array(images)
        if len(images_array.shape) == 3:
            images_array = np.expand_dims(images_array, 1)  # Add channel dimension
        
        images_tensor = torch.FloatTensor(images_array).to(self.device)
        
        # Extract embeddings
        with torch.no_grad():
            embeddings = self.model(images_tensor)
        
        return embeddings.cpu().numpy()
    
    def save_model(self, path: str):
        """
        Save model to file.
        
        Args:
            path: Path to save model
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'embedding_dim': self.embedding_dim,
            'is_trained': self.is_trained
        }, path)
        print(f"CNN model saved to {path}")
    
    def load_model(self, path: str) -> 'CNNFeatureExtractor':
        """
        Load model from file.
        
        Args:
            path: Path to load model from
            
        Returns:
            Self for method chaining
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.embedding_dim = checkpoint['embedding_dim']
        self.is_trained = checkpoint['is_trained']
        print(f"CNN model loaded from {path}")
        return self


def main():
    """Example usage of CNN model."""
    from utils.dataset_preparation import DatasetPreparation
    
    # Check if PyTorch is available
    try:
        import torch
    except ImportError:
        print("PyTorch not installed. Install with: pip install torch")
        return
    
    # Prepare dataset
    prep = DatasetPreparation()
    train_images, test_images, metadata = prep.get_train_test_split('orl', train_ratio=0.8)
    
    # Extract images and create labels
    train_imgs = [img for _, img, _ in train_images]
    train_labels = [hash(subj_id) % 1000 for _, _, subj_id in train_images]  # Simple label encoding
    
    test_imgs = [img for _, img, _ in test_images]
    
    # Create datasets
    train_dataset = FaceDataset(train_imgs, train_labels, augment=True)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # Train CNN
    print("\n" + "=" * 60)
    print("Training CNN Model")
    print("=" * 60)
    cnn_extractor = CNNFeatureExtractor(embedding_dim=128)
    cnn_extractor.train_model(train_loader, epochs=10, learning_rate=0.001)
    
    # Extract features
    print("\nExtracting features from test images...")
    test_features = cnn_extractor.extract_embedding_batch(test_imgs)
    print(f"✓ Extracted features: {test_features.shape}")
    
    # Save model
    cnn_extractor.save_model("cnn_model.pth")
    
    print("\n✓ CNN model training complete!")


if __name__ == "__main__":
    main()


