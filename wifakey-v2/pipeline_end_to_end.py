"""
Complete End-to-End AI + Biometric Key Generation Pipeline
Inspired by WiFaKey (2024) - Full Integration
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional
import argparse
import json
from datetime import datetime

# Import project modules
from utils.dataset_preparation import DatasetPreparation
from feature_extraction.pca_model import PCAModel
from feature_extraction.cnn_model import CNNFeatureExtractor, FaceDataset
from key_generation.key_generator import BiometricKeyGenerator
from encryption.crypto import AESEncryptor
from segmentation.face_detector import FaceDetector
from preprocessing.preprocessor import Preprocessor
from torch.utils.data import DataLoader


class BiometricKeyPipeline:
    """
    Complete end-to-end pipeline for biometric key generation.
    """
    
    def __init__(self, data_dir: str = "data", models_dir: str = "models", 
                 random_seed: int = 42):
        """
        Initialize pipeline.
        
        Args:
            data_dir: Directory for datasets
            models_dir: Directory for saved models
            random_seed: Random seed for reproducibility
        """
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # Initialize components
        self.dataset_prep = DatasetPreparation(data_dir=data_dir, random_seed=random_seed)
        self.face_detector = FaceDetector()
        self.preprocessor = Preprocessor(target_size=(112, 112))
        self.key_generator = BiometricKeyGenerator(key_length=256)
        
        # Models (will be loaded/trained)
        self.pca_model = None
        self.cnn_model = None
        self.current_model_type = None
    
    def prepare_dataset(self, dataset_name: str = 'orl', train_ratio: float = 0.8) -> Tuple[List, List]:
        """
        Prepare and split dataset.
        
        Args:
            dataset_name: 'orl', 'lfw', or 'custom'
            train_ratio: Training data ratio
            
        Returns:
            Tuple of (train_images, test_images, metadata)
        """
        print("=" * 70)
        print("Step 1: Dataset Preparation")
        print("=" * 70)
        
        train_images, test_images, metadata = self.dataset_prep.get_train_test_split(
            dataset_name, train_ratio=train_ratio
        )
        
        print(f"[OK] Dataset prepared: {len(train_images)} train, {len(test_images)} test images")
        return train_images, test_images, metadata
    
    def train_pca_model(self, train_images: List, n_components: int = 50, 
                       save: bool = True) -> PCAModel:
        """
        Train PCA model.
        
        Args:
            train_images: List of (filepath, image, subject_id) tuples
            n_components: Number of PCA components
            save: Whether to save model
            
        Returns:
            Trained PCA model
        """
        print("\n" + "=" * 70)
        print("Step 2: Training PCA Model")
        print("=" * 70)
        
        # Extract images
        train_imgs = [img for _, img, _ in train_images]
        
        # Train PCA
        self.pca_model = PCAModel(n_components=n_components)
        self.pca_model.train_pca(train_imgs)
        self.current_model_type = 'pca'
        
        # Visualize eigenfaces
        eigenface_path = self.models_dir / "eigenfaces.png"
        self.pca_model.visualize_eigenfaces(n_faces=10, save_path=str(eigenface_path))
        
        # Save model
        if save:
            model_path = self.models_dir / "pca_model.pkl"
            self.pca_model.save_pca_model(str(model_path))
        
        print(f"[OK] PCA model trained and saved")
        return self.pca_model
    
    def train_cnn_model(self, train_images: List, embedding_dim: int = 128,
                       epochs: int = 20, learning_rate: float = 0.001,
                       save: bool = True) -> Optional[CNNFeatureExtractor]:
        """
        Train CNN model (optional).
        
        Args:
            train_images: List of (filepath, image, subject_id) tuples
            embedding_dim: Embedding dimension
            epochs: Number of training epochs
            learning_rate: Learning rate
            save: Whether to save model
            
        Returns:
            Trained CNN model or None if PyTorch not available
        """
        try:
            import torch
        except ImportError:
            print("PyTorch not installed. Skipping CNN training.")
            return None
        
        print("\n" + "=" * 70)
        print("Step 3: Training CNN Model (Optional)")
        print("=" * 70)
        
        # Extract images and labels
        train_imgs = [img for _, img, _ in train_images]
        train_labels = [hash(subj_id) % 1000 for _, _, subj_id in train_images]
        
        # Create dataset
        train_dataset = FaceDataset(train_imgs, train_labels, augment=True)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        
        # Train CNN
        self.cnn_model = CNNFeatureExtractor(embedding_dim=embedding_dim)
        self.cnn_model.train_model(train_loader, epochs=epochs, learning_rate=learning_rate)
        self.current_model_type = 'cnn'
        
        # Save model
        if save:
            model_path = self.models_dir / "cnn_model.pth"
            self.cnn_model.save_model(str(model_path))
        
        print(f"[OK] CNN model trained and saved")
        return self.cnn_model
    
    def load_model(self, model_type: str = 'pca'):
        """
        Load pre-trained model.
        
        Args:
            model_type: 'pca' or 'cnn'
        """
        if model_type == 'pca':
            model_path = self.models_dir / "pca_model.pkl"
            if model_path.exists():
                self.pca_model = PCAModel()
                self.pca_model.load_pca_model(str(model_path))
                self.current_model_type = 'pca'
                print(f"[OK] PCA model loaded from {model_path}")
            else:
                raise FileNotFoundError(f"PCA model not found at {model_path}")
        elif model_type == 'cnn':
            model_path = self.models_dir / "cnn_model.pth"
            if model_path.exists():
                self.cnn_model = CNNFeatureExtractor()
                self.cnn_model.load_model(str(model_path))
                self.current_model_type = 'cnn'
                print(f"[OK] CNN model loaded from {model_path}")
            else:
                raise FileNotFoundError(f"CNN model not found at {model_path}")
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract features from image using current model.
        
        Args:
            image: Preprocessed face image
            
        Returns:
            Feature vector
        """
        if self.current_model_type == 'pca':
            if self.pca_model is None:
                raise ValueError("PCA model not loaded. Train or load model first.")
            return self.pca_model.extract_features(image)
        elif self.current_model_type == 'cnn':
            if self.cnn_model is None:
                raise ValueError("CNN model not loaded. Train or load model first.")
            return self.cnn_model.extract_embedding(image)
        else:
            raise ValueError("No model selected. Train or load a model first.")
    
    def generate_key_from_image(self, image_path: str, model_type: str = 'pca',
                               quantization_method: str = 'uniform') -> Tuple[bytes, dict]:
        """
        Complete pipeline: Image → Features → Key
        
        Args:
            image_path: Path to face image
            model_type: 'pca' or 'cnn'
            quantization_method: 'uniform' or 'adaptive'
            
        Returns:
            Tuple of (key, metadata)
        """
        print("\n" + "=" * 70)
        print("Key Generation Pipeline")
        print("=" * 70)
        
        # Load and preprocess image
        print(f"1. Loading image: {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Detect face
        print("2. Detecting face...")
        face = self.face_detector.detect_and_extract(image, target_size=(112, 112))
        if face is None:
            raise ValueError("No face detected in image")
        print("   [OK] Face detected")
        
        # Preprocess
        print("3. Preprocessing face...")
        processed = self.preprocessor.preprocess(face, normalize_method='minmax')
        print("   [OK] Face preprocessed")
        
        # Load model if needed
        if (model_type == 'pca' and self.pca_model is None) or \
           (model_type == 'cnn' and self.cnn_model is None):
            self.load_model(model_type)
        
        self.current_model_type = model_type
        
        # Extract features
        print(f"4. Extracting features using {model_type.upper()}...")
        features = self.extract_features(processed)
        print(f"   [OK] Features extracted: shape {features.shape}")
        
        # Generate key
        print("5. Generating biometric key...")
        key = self.key_generator.generate_key(features, method=quantization_method)
        entropy = self.key_generator.get_key_entropy(key)
        print(f"   [OK] Key generated: {len(key)} bytes ({len(key)*8} bits)")
        print(f"   [OK] Key entropy: {entropy:.2f} bits")
        
        # Metadata
        metadata = {
            'image_path': image_path,
            'model_type': model_type,
            'quantization_method': quantization_method,
            'feature_shape': features.shape,
            'key_length': len(key) * 8,
            'key_entropy': float(entropy),
            'key_hex': key.hex(),
            'timestamp': datetime.now().isoformat()
        }
        
        return key, metadata
    
    def test_pipeline(self, test_images: List, num_samples: int = 10,
                     model_type: str = 'pca') -> dict:
        """
        Test pipeline on sample images.
        
        Args:
            test_images: List of test images
            num_samples: Number of samples to test
            model_type: 'pca' or 'cnn'
            
        Returns:
            Test results dictionary
        """
        print("\n" + "=" * 70)
        print("Pipeline Testing")
        print("=" * 70)
        
        # Load model
        self.load_model(model_type)
        
        # Test on samples
        samples = test_images[:min(num_samples, len(test_images))]
        results = []
        
        for idx, (filepath, image, subject_id) in enumerate(samples):
            print(f"\nTesting sample {idx+1}/{len(samples)}: {Path(filepath).name}")
            try:
                key, metadata = self.generate_key_from_image(
                    filepath, model_type=model_type
                )
                metadata['subject_id'] = subject_id
                metadata['success'] = True
                results.append(metadata)
                print(f"   [OK] Success - Key: {key.hex()[:32]}...")
            except Exception as e:
                print(f"   [FAIL] Failed: {e}")
                results.append({
                    'filepath': filepath,
                    'subject_id': subject_id,
                    'success': False,
                    'error': str(e)
                })
        
        # Summary
        successful = sum(1 for r in results if r.get('success', False))
        print(f"\n[OK] Testing complete: {successful}/{len(samples)} successful")
        
        return {
            'results': results,
            'summary': {
                'total': len(samples),
                'successful': successful,
                'failed': len(samples) - successful
            }
        }
    
    def compare_keys(self, image_paths: List[str], model_type: str = 'pca') -> dict:
        """
        Compare keys generated from different images.
        Useful for testing key stability (same person) vs uniqueness (different person).
        
        Args:
            image_paths: List of image paths
            model_type: 'pca' or 'cnn'
            
        Returns:
            Comparison results
        """
        print("\n" + "=" * 70)
        print("Key Comparison Analysis")
        print("=" * 70)
        
        self.load_model(model_type)
        
        keys = []
        metadata_list = []
        
        for image_path in image_paths:
            try:
                key, metadata = self.generate_key_from_image(image_path, model_type=model_type)
                keys.append(key)
                metadata_list.append(metadata)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue
        
        # Compare keys
        print("\nKey Comparison:")
        print("-" * 70)
        
        comparisons = []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                key1, key2 = keys[i], keys[j]
                
                # Hamming distance
                key1_bits = np.unpackbits(np.frombuffer(key1, dtype=np.uint8))
                key2_bits = np.unpackbits(np.frombuffer(key2, dtype=np.uint8))
                hamming_dist = np.sum(key1_bits != key2_bits) / len(key1_bits)
                
                # Byte comparison
                matching_bytes = sum(1 for b1, b2 in zip(key1, key2) if b1 == b2)
                byte_similarity = matching_bytes / len(key1)
                
                comparison = {
                    'image1': Path(image_paths[i]).name,
                    'image2': Path(image_paths[j]).name,
                    'hamming_distance': float(hamming_dist),
                    'byte_similarity': float(byte_similarity),
                    'keys_match': key1 == key2
                }
                comparisons.append(comparison)
                
                print(f"{Path(image_paths[i]).name} vs {Path(image_paths[j]).name}:")
                print(f"  Hamming distance: {hamming_dist:.4f}")
                print(f"  Byte similarity: {byte_similarity:.4f}")
                print(f"  Keys match: {key1 == key2}")
        
        return {
            'keys': [k.hex() for k in keys],
            'comparisons': comparisons,
            'metadata': metadata_list
        }
    
    def save_results(self, results: dict, output_path: str):
        """
        Save results to JSON file.
        
        Args:
            results: Results dictionary
            output_path: Output file path
        """
        # Convert numpy types to Python types for JSON
        def convert_to_json(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_json(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_json(item) for item in obj]
            return obj
        
        json_results = convert_to_json(results)
        
        with open(output_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"[OK] Results saved to {output_path}")


def main():
    """Main pipeline execution."""
    parser = argparse.ArgumentParser(
        description='Complete End-to-End Biometric Key Generation Pipeline'
    )
    parser.add_argument('--dataset', type=str, default='orl',
                       choices=['orl', 'lfw', 'custom'],
                       help='Dataset to use')
    parser.add_argument('--model', type=str, default='pca',
                       choices=['pca', 'cnn', 'both'],
                       help='Model to train/use')
    parser.add_argument('--train', action='store_true',
                       help='Train models')
    parser.add_argument('--test', action='store_true',
                       help='Test pipeline on sample images')
    parser.add_argument('--generate-key', type=str,
                       help='Generate key from single image path')
    parser.add_argument('--compare', nargs='+',
                       help='Compare keys from multiple images')
    parser.add_argument('--n-components', type=int, default=50,
                       help='Number of PCA components')
    parser.add_argument('--embedding-dim', type=int, default=128,
                       help='CNN embedding dimension')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs (CNN)')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                       help='Training data ratio')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = BiometricKeyPipeline()
    
    # Prepare dataset
    train_images, test_images, metadata = pipeline.prepare_dataset(
        dataset_name=args.dataset,
        train_ratio=args.train_ratio
    )
    
    # Train models
    if args.train:
        if args.model in ['pca', 'both']:
            pipeline.train_pca_model(train_images, n_components=args.n_components)
        
        if args.model in ['cnn', 'both']:
            pipeline.train_cnn_model(
                train_images,
                embedding_dim=args.embedding_dim,
                epochs=args.epochs
            )
    
    # Test pipeline
    if args.test:
        model_type = 'pca' if args.model == 'pca' else 'cnn' if args.model == 'cnn' else 'pca'
        results = pipeline.test_pipeline(test_images, num_samples=10, model_type=model_type)
        pipeline.save_results(results, "test_results.json")
    
    # Generate key from single image
    if args.generate_key:
        key, metadata = pipeline.generate_key_from_image(args.generate_key)
        print(f"\n[OK] Key generated: {key.hex()}")
        pipeline.save_results({'key_generation': metadata}, "key_result.json")
    
    # Compare keys
    if args.compare:
        comparison = pipeline.compare_keys(args.compare)
        pipeline.save_results(comparison, "key_comparison.json")
    
    print("\n" + "=" * 70)
    print("Pipeline Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

