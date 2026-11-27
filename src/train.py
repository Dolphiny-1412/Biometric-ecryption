"""
Training script for DFH model.
Implements cross-entropy loss for classification and hash loss for quantization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from typing import Tuple, Dict
import json

from dfh_model import DFHModel, create_model
from utils import save_checkpoint, load_checkpoint


class HashLoss(nn.Module):
    """
    Hash loss combining entropy loss and quantization loss.
    Encourages binary hash codes with good discriminative power.
    """
    
    def __init__(self, alpha: float = 0.1, beta: float = 0.1):
        """
        Args:
            alpha: Weight for entropy loss (encourages balanced bits)
            beta: Weight for quantization loss (encourages binary values)
        """
        super(HashLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
    
    def forward(self, continuous_hash: torch.Tensor) -> torch.Tensor:
        """
        Compute hash loss.
        
        Args:
            continuous_hash: Continuous hash values (B, hash_bits) in [-1, 1]
            
        Returns:
            Hash loss value
        """
        # Entropy loss: encourage balanced bits (mean close to 0)
        mean_hash = continuous_hash.mean(dim=0)  # (hash_bits,)
        entropy_loss = torch.mean(mean_hash ** 2)
        
        # Quantization loss: encourage values close to -1 or 1
        # Penalize values far from the extremes
        quantization_loss = torch.mean((1 - torch.abs(continuous_hash)) ** 2)
        
        total_loss = self.alpha * entropy_loss + self.beta * quantization_loss
        
        return total_loss


def train_epoch(
    model: DFHModel,
    train_loader: DataLoader,
    criterion: nn.Module,
    hash_criterion: HashLoss,
    optimizer: optim.Optimizer,
    device: torch.device,
    lambda_hash: float = 0.1
) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Returns:
        Dictionary with loss values
    """
    model.train()
    running_loss = 0.0
    running_cls_loss = 0.0
    running_hash_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        logits, continuous_hash = model(images)
        
        # Classification loss
        cls_loss = criterion(logits, labels)
        
        # Hash loss
        hash_loss = hash_criterion(continuous_hash)
        
        # Total loss
        total_loss = cls_loss + lambda_hash * hash_loss
        
        # Backward pass
        total_loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += total_loss.item()
        running_cls_loss += cls_loss.item()
        running_hash_loss += hash_loss.item()
        
        _, predicted = torch.max(logits.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{running_loss / (total / labels.size(0)):.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_cls_loss = running_cls_loss / len(train_loader)
    epoch_hash_loss = running_hash_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return {
        'loss': epoch_loss,
        'cls_loss': epoch_cls_loss,
        'hash_loss': epoch_hash_loss,
        'acc': epoch_acc
    }


def validate(
    model: DFHModel,
    val_loader: DataLoader,
    criterion: nn.Module,
    hash_criterion: HashLoss,
    device: torch.device,
    lambda_hash: float = 0.1
) -> Dict[str, float]:
    """
    Validate model.
    
    Returns:
        Dictionary with loss and accuracy values
    """
    model.eval()
    running_loss = 0.0
    running_cls_loss = 0.0
    running_hash_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            logits, continuous_hash = model(images)
            
            # Losses
            cls_loss = criterion(logits, labels)
            hash_loss = hash_criterion(continuous_hash)
            total_loss = cls_loss + lambda_hash * hash_loss
            
            # Statistics
            running_loss += total_loss.item()
            running_cls_loss += cls_loss.item()
            running_hash_loss += hash_loss.item()
            
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(val_loader)
    epoch_cls_loss = running_cls_loss / len(val_loader)
    epoch_hash_loss = running_hash_loss / len(val_loader)
    epoch_acc = 100 * correct / total
    
    return {
        'loss': epoch_loss,
        'cls_loss': epoch_cls_loss,
        'hash_loss': epoch_hash_loss,
        'acc': epoch_acc
    }


def train_model(
    model: DFHModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 30,
    learning_rate: float = 1e-4,
    lambda_hash: float = 0.1,
    device: torch.device = None,
    save_dir: str = "models",
    resume_from: str = None
) -> Dict:
    """
    Complete training pipeline.
    
    Args:
        model: DFH model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        lambda_hash: Weight for hash loss
        device: Device to train on
        save_dir: Directory to save checkpoints
        resume_from: Path to checkpoint to resume from
        
    Returns:
        Training history dictionary
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Training on device: {device}")
    
    # Move model to device
    model = model.to(device)
    
    # Loss functions
    criterion = nn.CrossEntropyLoss()
    hash_criterion = HashLoss(alpha=0.1, beta=0.1)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    # Learning rate scheduler
    # Note: Some PyTorch versions do not support 'verbose' kwarg here.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Resume from checkpoint if provided
    start_epoch = 0
    best_val_acc = 0.0
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        checkpoint = load_checkpoint(resume_from, model, optimizer)
        start_epoch = checkpoint['epoch']
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        history = checkpoint.get('history', history)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Training loop with overall epoch progress
    num_total_epochs = num_epochs
    num_done_epochs = start_epoch

    epoch_iter = range(start_epoch, num_epochs)
    epoch_iter = tqdm(
        epoch_iter,
        total=num_epochs - start_epoch,
        desc="Training epochs",
        position=0
    )

    for epoch in epoch_iter:
        print(f"\nEpoch {epoch + 1}/{num_total_epochs}")
        print("-" * 50)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, hash_criterion,
            optimizer, device, lambda_hash
        )
        
        # Validate
        val_metrics = validate(
            model, val_loader, criterion, hash_criterion,
            device, lambda_hash
        )
        
        # Update learning rate
        scheduler.step(val_metrics['loss'])
        
        # Save history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['acc'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['acc'])
        
        # Print metrics
        print(f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['acc']:.2f}%")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['acc']:.2f}%")
        
        # Save checkpoint
        is_best = val_metrics['acc'] > best_val_acc
        if is_best:
            best_val_acc = val_metrics['acc']
        
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
            'history': history,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics
        }
        
        # Save latest
        save_checkpoint(checkpoint, os.path.join(save_dir, 'latest.pth'))
        
        # Save best
        if is_best:
            save_checkpoint(checkpoint, os.path.join(save_dir, 'best.pth'))
            print(f"Saved best model with val acc: {best_val_acc:.2f}%")
        
        # Save history to JSON
        with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
    
    print("\nTraining completed!")
    return history


if __name__ == "__main__":
    # This will be called from run_all.py or colab_train.py
    pass

