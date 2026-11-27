"""
Single-file training script for Google Colab.
Contains all necessary code in one file for easy Colab execution.
"""

# ============================================================================
# IMPORTS
# ============================================================================

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
import cv2
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
from Crypto.Hash import SHA3_512

# ============================================================================
# DATASET
# ============================================================================

class LFWDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = int(self.labels[idx])
        
        if len(image.shape) == 2:
            image = torch.FloatTensor(image).unsqueeze(0)
        else:
            image = torch.FloatTensor(image)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def load_lfw_data(min_faces_per_person=20, target_size=(128, 128), test_size=0.2, batch_size=32):
    """Load and preprocess LFW dataset."""
    print("Downloading LFW dataset...")
    lfw_people = fetch_lfw_people(
        data_home="data",
        min_faces_per_person=min_faces_per_person,
        resize=0.5,
        color=False,
        download_if_missing=True
    )
    
    images = lfw_people.images
    labels = lfw_people.target
    target_names = lfw_people.target_names
    
    print(f"Downloaded {len(images)} images from {len(target_names)} people")
    
    # Preprocess: resize and normalize
    processed = []
    for img in images:
        resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        processed.append(normalized)
    
    processed_images = np.array(processed)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        processed_images, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    # Create loaders
    train_dataset = LFWDataset(X_train, y_train)
    test_dataset = LFWDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader, len(target_names)


# ============================================================================
# MODEL
# ============================================================================

class DFHModel(nn.Module):
    def __init__(self, input_size=(128, 128), num_classes=100, hash_bits=256, dropout=0.5):
        super(DFHModel, self).__init__()
        self.hash_bits = hash_bits
        
        # Conv blocks
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv5 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.conv7 = nn.Conv2d(256, 512, 3, padding=1)
        self.bn7 = nn.BatchNorm2d(512)
        self.conv8 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn8 = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(512, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(dropout)
        self.hash_layer = nn.Linear(512, hash_bits)
        self.classifier = nn.Linear(hash_bits, num_classes)
    
    def forward(self, x, return_hash=False):
        x = nn.functional.relu(self.bn1(self.conv1(x)))
        x = nn.functional.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        
        x = nn.functional.relu(self.bn3(self.conv3(x)))
        x = nn.functional.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        
        x = nn.functional.relu(self.bn5(self.conv5(x)))
        x = nn.functional.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        
        x = nn.functional.relu(self.bn7(self.conv7(x)))
        x = nn.functional.relu(self.bn8(self.conv8(x)))
        x = self.pool4(x)
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        x = nn.functional.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout1(x)
        
        continuous_hash = torch.tanh(self.hash_layer(x))
        binary_hash = (continuous_hash > 0).float()
        logits = self.classifier(continuous_hash)
        
        if return_hash:
            return logits, continuous_hash, binary_hash
        return logits, continuous_hash
    
    def get_hash_code(self, x):
        self.eval()
        with torch.no_grad():
            _, _, binary_hash = self.forward(x, return_hash=True)
        return binary_hash


# ============================================================================
# LOSS
# ============================================================================

class HashLoss(nn.Module):
    def __init__(self, alpha=0.1, beta=0.1):
        super(HashLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
    
    def forward(self, continuous_hash):
        mean_hash = continuous_hash.mean(dim=0)
        entropy_loss = torch.mean(mean_hash ** 2)
        quantization_loss = torch.mean((1 - torch.abs(continuous_hash)) ** 2)
        return self.alpha * entropy_loss + self.beta * quantization_loss


# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model, train_loader, criterion, hash_criterion, optimizer, device, lambda_hash=0.1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in tqdm(train_loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        logits, continuous_hash = model(images)
        cls_loss = criterion(logits, labels)
        hash_loss = hash_criterion(continuous_hash)
        total_loss = cls_loss + lambda_hash * hash_loss
        
        total_loss.backward()
        optimizer.step()
        
        running_loss += total_loss.item()
        _, predicted = torch.max(logits.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    return running_loss / len(train_loader), 100 * correct / total


def validate(model, val_loader, criterion, hash_criterion, device, lambda_hash=0.1):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)
            
            logits, continuous_hash = model(images)
            cls_loss = criterion(logits, labels)
            hash_loss = hash_criterion(continuous_hash)
            total_loss = cls_loss + lambda_hash * hash_loss
            
            running_loss += total_loss.item()
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return running_loss / len(val_loader), 100 * correct / total


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def main():
    # Configuration
    config = {
        'min_faces_per_person': 20,
        'target_size': (128, 128),
        'test_size': 0.2,
        'batch_size': 32,
        'hash_bits': 256,
        'num_epochs': 30,
        'learning_rate': 1e-4,
        'lambda_hash': 0.1
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading dataset...")
    train_loader, test_loader, num_classes = load_lfw_data(
        min_faces_per_person=config['min_faces_per_person'],
        target_size=config['target_size'],
        test_size=config['test_size'],
        batch_size=config['batch_size']
    )
    print(f"Number of classes: {num_classes}")
    
    # Create model
    model = DFHModel(num_classes=num_classes, hash_bits=config['hash_bits']).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    hash_criterion = HashLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training
    print("\nStarting training...")
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, hash_criterion, optimizer, device, config['lambda_hash']
        )
        val_loss, val_acc = validate(
            model, test_loader, criterion, hash_criterion, device, config['lambda_hash']
        )
        
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
            }, 'best_model.pth')
            print(f"Saved best model (val acc: {best_val_acc:.2f}%)")
    
    print("\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    # Save history
    with open('training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\nTo evaluate and generate hash codes, run the evaluation code separately.")


if __name__ == "__main__":
    main()

