"""
Script to evaluate trained model and compute accuracy scores.
"""

import torch
import torch.nn as nn
import numpy as np
import os
import sys
from pathlib import Path
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
import cv2
from torch.utils.data import Dataset, DataLoader

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from dfh_model import DFHModel
from hash_encrypt import generate_hash_codes
from metrics import compute_all_metrics


class LFWDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = int(self.labels[idx])
        
        if len(image.shape) == 2:
            image = torch.FloatTensor(image).unsqueeze(0)
        else:
            image = torch.FloatTensor(image)
        
        return image, label


def preprocess_images(images, target_size=(128, 128)):
    """Preprocess images: resize and normalize."""
    processed = []
    for img in images:
        resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        processed.append(normalized)
    return np.array(processed)


def evaluate_classification_accuracy(model, test_loader, device):
    """Evaluate classification accuracy."""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            logits, _ = model(images)
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy


def main():
    print("=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)
    
    # Check for model file
    model_paths = [
        "best_model.pth",
        "models/best_model.pth",
        "models/best.pth"
    ]
    
    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if model_path is None:
        print("❌ ERROR: No trained model found!")
        print("   Looked for:")
        for path in model_paths:
            print(f"     - {path}")
        print("\n   Please train a model first using dfh_training.ipynb")
        return
    
    print(f"✓ Found model: {model_path}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}")
    
    # Load checkpoint
    print(f"\nLoading checkpoint from {model_path}...")
    try:
        checkpoint = torch.load(model_path, map_location=device)
        print("✓ Checkpoint loaded successfully")
    except Exception as e:
        print(f"❌ ERROR: Failed to load checkpoint: {e}")
        return
    
    # Get model parameters
    num_classes = checkpoint.get('num_classes', 100)
    hash_bits = checkpoint.get('hash_bits', 256)
    
    # Try to infer from checkpoint
    if 'train_config' in checkpoint:
        train_config = checkpoint['train_config']
        num_classes = train_config.get('num_classes', num_classes)
    
    # Try to infer from model state dict (check classifier size)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    if any('classifier.weight' in k or 'classifier.bias' in k for k in state_dict.keys()):
        # Find classifier weight key
        classifier_key = None
        for k in state_dict.keys():
            if 'classifier.weight' in k:
                classifier_key = k
                break
        if classifier_key:
            num_classes = state_dict[classifier_key].shape[0]
            print(f"  Inferred number of classes from model: {num_classes}")
    
    print(f"  Number of classes: {num_classes}")
    print(f"  Hash bits: {hash_bits}")
    
    if 'best_val_acc' in checkpoint:
        print(f"  Best validation accuracy (from training): {checkpoint['best_val_acc']:.2f}%")
    if 'epoch' in checkpoint:
        print(f"  Trained for {checkpoint['epoch']} epochs")
    
    # Create model
    print(f"\nCreating model...")
    model = DFHModel(
        input_size=(128, 128),
        num_classes=num_classes,
        hash_bits=hash_bits,
        dropout=0.5
    ).to(device)
    
    # Load weights
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    
    # Handle torch.compile() prefix (_orig_mod.)
    if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
        print("  Detected compiled model, removing _orig_mod. prefix...")
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('_orig_mod.'):
                new_key = k.replace('_orig_mod.', '')
                new_state_dict[new_key] = v
            else:
                new_state_dict[k] = v
        state_dict = new_state_dict
    
    model.load_state_dict(state_dict, strict=False)
    
    model.eval()
    print("✓ Model created and loaded")
    
    # Load test data
    print(f"\nLoading LFW dataset for evaluation...")
    try:
        lfw_people = fetch_lfw_people(
            data_home="data",
            min_faces_per_person=20,
            resize=0.5,
            color=False,
            download_if_missing=True
        )
        
        images = lfw_people.images
        labels = lfw_people.target
        target_names = lfw_people.target_names
        
        print(f"✓ Loaded {len(images)} images from {len(target_names)} people")
        
        # Preprocess
        print("Preprocessing images...")
        processed_images = preprocess_images(images, target_size=(128, 128))
        
        # Split (use same split as training if possible)
        X_train, X_test, y_train, y_test = train_test_split(
            processed_images, labels,
            test_size=0.2,
            random_state=42,
            stratify=labels
        )
        
        print(f"✓ Test set: {len(X_test)} images")
        
        # Create dataset and loader
        test_dataset = LFWDataset(X_test, y_test)
        test_loader = DataLoader(
            test_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=0
        )
        
    except Exception as e:
        print(f"❌ ERROR: Failed to load dataset: {e}")
        return
    
    # Evaluate classification accuracy
    print(f"\n{'=' * 70}")
    print("EVALUATING CLASSIFICATION ACCURACY")
    print("=" * 70)
    
    accuracy = evaluate_classification_accuracy(model, test_loader, device)
    print(f"\n✓ Classification Accuracy: {accuracy:.2f}%")
    
    # Evaluate biometric verification metrics
    print(f"\n{'=' * 70}")
    print("EVALUATING BIOMETRIC VERIFICATION METRICS")
    print("=" * 70)
    
    print("Generating hash codes...")
    hash_codes, hash_labels = generate_hash_codes(model, test_loader, device)
    print(f"✓ Generated {len(hash_codes)} hash codes")
    
    print("Computing verification metrics...")
    metrics, distances, is_genuine = compute_all_metrics(hash_codes, hash_labels)
    
    # Print results
    print(f"\n{'=' * 70}")
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n📊 CLASSIFICATION METRICS:")
    print(f"   Accuracy: {accuracy:.2f}%")
    
    print(f"\n🔐 BIOMETRIC VERIFICATION METRICS:")
    print(f"   EER (Equal Error Rate): {metrics['EER']*100:.2f}%")
    print(f"   GAR@FAR=0.01: {metrics['GAR_at_FAR_0.01']*100:.2f}%")
    print(f"   GAR@FAR=0.001: {metrics['GAR_at_FAR_0.001']*100:.2f}%")
    print(f"   Optimal Threshold: {metrics['optimal_threshold']:.4f}")
    print(f"   GAR at Optimal Threshold: {metrics['GAR_at_optimal']*100:.2f}%")
    
    if 'FAR' in metrics:
        print(f"   FAR: {metrics['FAR']*100:.2f}%")
    if 'FRR' in metrics:
        print(f"   FRR: {metrics['FRR']*100:.2f}%")
    
    print(f"\n{'=' * 70}")
    print("✓ Evaluation completed!")
    print("=" * 70)
    
    # Save results
    results = {
        'model_path': model_path,
        'classification_accuracy': accuracy,
        'verification_metrics': metrics,
        'num_classes': num_classes,
        'hash_bits': hash_bits
    }
    
    import json
    results_file = "evaluation_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()

