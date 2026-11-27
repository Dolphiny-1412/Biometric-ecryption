"""
Main Pipeline for Biometric Encryption System
Complete end-to-end pipeline inspired by WiFaKey paper.
Implements classical image processing for face-based key generation.
"""

import os
import sys
import numpy as np
import cv2
from pathlib import Path

# Import modules
from preprocessing import Preprocessor
from segmentation import FaceDetector
from feature_extraction import PCAExtractor
from key_generation import BiometricKeyGenerator
from encryption import AESEncryptor
from evaluation import PerformanceEvaluator
from utils import Visualizer, DataLoader


def main():
    """
    Main pipeline for biometric encryption system.
    """
    print("=" * 70)
    print("WiFaKey: Biometric Encryption System - Main Pipeline")
    print("Generating Cryptographic Keys from Face Images")
    print("=" * 70)
    
    # Configuration
    DATA_PATH = "data/orl_faces"  # Change to your dataset path
    TARGET_SIZE = (100, 100)
    N_COMPONENTS = 50
    TRAIN_RATIO = 0.7
    KEY_LENGTH = 256  # 128 or 256 bits
    
    # Initialize components
    print("\n[1/8] Initializing components...")
    preprocessor = Preprocessor(target_size=TARGET_SIZE)
    face_detector = FaceDetector()
    pca_extractor = PCAExtractor(n_components=N_COMPONENTS)
    key_generator = BiometricKeyGenerator(key_length=KEY_LENGTH)
    evaluator = PerformanceEvaluator()
    visualizer = Visualizer()
    
    # Load dataset
    print(f"\n[2/8] Loading dataset from {DATA_PATH}...")
    try:
        if os.path.exists(DATA_PATH):
            images = DataLoader.load_orl_dataset(DATA_PATH)
        else:
            # Try alternative paths
            alt_paths = ["data/images", "data"]
            images = []
            for path in alt_paths:
                if os.path.exists(path):
                    images = DataLoader.load_images_from_directory(path)
                    break
        
        if len(images) == 0:
            print("ERROR: No images found! Please check the data path.")
            print("Creating sample data directory structure...")
            os.makedirs("data", exist_ok=True)
            print("Please add face images to the 'data' directory and run again.")
            return
        
        print(f"✓ Loaded {len(images)} images")
    except Exception as e:
        print(f"ERROR loading dataset: {e}")
        return
    
    # Split into train/test
    print(f"\n[3/8] Splitting data (train: {TRAIN_RATIO*100}%, test: {(1-TRAIN_RATIO)*100}%)...")
    train_images, test_images = DataLoader.create_train_test_split(
        images, train_ratio=TRAIN_RATIO, organize_by_subject=True
    )
    print(f"✓ Training images: {len(train_images)}")
    print(f"✓ Test images: {len(test_images)}")
    
    # Process training images
    print("\n[4/8] Processing training images (face detection and preprocessing)...")
    processed_train = []
    train_filepaths = []
    
    for idx, (filepath, image) in enumerate(train_images):
        # Detect and extract face
        face = face_detector.detect_and_extract(image, target_size=TARGET_SIZE)
        if face is not None:
            # Preprocess
            processed = preprocessor.preprocess(face, normalize_method='minmax')
            processed_train.append(processed.flatten())
            train_filepaths.append(filepath)
        
        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(train_images)} images...")
    
    if len(processed_train) == 0:
        print("ERROR: No faces detected in training images!")
        return
    
    print(f"✓ Successfully processed {len(processed_train)} faces")
    
    # Train PCA model
    print(f"\n[5/8] Training PCA model ({N_COMPONENTS} components)...")
    pca_extractor.fit(processed_train)
    print("✓ PCA model trained successfully!")
    
    # Show explained variance
    explained_var = pca_extractor.get_explained_variance()
    total_variance = explained_var.sum()
    print(f"✓ Total variance explained: {total_variance:.2%}")
    
    # Extract features for all training images
    train_features = pca_extractor.transform(processed_train)
    print(f"✓ Feature extraction complete. Feature shape: {train_features.shape}")
    
    # Process test images
    print("\n[6/8] Processing test images...")
    test_features = []
    test_filepaths = []
    
    for filepath, image in test_images:
        face = face_detector.detect_and_extract(image, target_size=TARGET_SIZE)
        if face is not None:
            processed = preprocessor.preprocess(face, normalize_method='minmax')
            features = pca_extractor.transform_single(processed)
            test_features.append(features)
            test_filepaths.append(filepath)
    
    print(f"✓ Processed {len(test_features)} test faces")
    
    # Generate biometric keys (example)
    print("\n[7/8] Generating biometric keys...")
    if len(train_features) > 0:
        sample_features = train_features[0]
        key = key_generator.generate_key(sample_features, method='uniform')
        print(f"✓ Generated key (hex): {key.hex()[:32]}...")
        print(f"✓ Key length: {len(key)} bytes ({len(key) * 8} bits)")
        
        # Calculate key entropy
        entropy = key_generator.get_key_entropy(key)
        print(f"✓ Key entropy: {entropy:.2f} bits")
        
        # Example encryption
        encryptor = AESEncryptor(key)
        test_message = "Hello, WiFaKey Biometric Encryption!"
        ciphertext, iv = encryptor.encrypt(test_message)
        print(f"\n  Encryption Example:")
        print(f"    Plaintext: {test_message}")
        print(f"    Ciphertext (hex): {ciphertext.hex()[:32]}...")
        
        # Decrypt
        decrypted = encryptor.decrypt(ciphertext, iv)
        print(f"    Decrypted: {decrypted.decode('utf-8')}")
        
        if decrypted.decode('utf-8') == test_message:
            print("    ✓ Encryption/Decryption verified!")
        else:
            print("    ✗ Encryption/Decryption error!")
    
    # Evaluate performance
    print("\n" + "=" * 70)
    print("Performance Evaluation")
    print("=" * 70)
    
    # Organize by subject for evaluation
    subjects = DataLoader.organize_by_subject(images)
    subject_features = {}
    
    all_processed = []
    all_filepaths = []
    for filepath, image in images:
        face = face_detector.detect_and_extract(image, target_size=TARGET_SIZE)
        if face is not None:
            processed = preprocessor.preprocess(face, normalize_method='minmax')
            features = pca_extractor.transform_single(processed)
            all_processed.append(processed)
            all_filepaths.append(filepath)
            
            # Get subject ID
            path_parts = Path(filepath).parts
            subject_id = None
            for part in path_parts:
                if part.startswith('s') and part[1:].isdigit():
                    subject_id = part
                    break
            if subject_id is None:
                subject_id = Path(filepath).parent.name
            
            if subject_id not in subject_features:
                subject_features[subject_id] = []
            subject_features[subject_id].append(features)
    
    # Create genuine and impostor pairs
    genuine_pairs = []
    impostor_pairs = []
    
    subject_ids = list(subject_features.keys())
    print(f"\nProcessing {len(subject_ids)} subjects...")
    
    for subject_id in subject_ids:
        features = subject_features[subject_id]
        # Genuine pairs (same subject)
        for i in range(len(features)):
            for j in range(i + 1, min(i + 3, len(features))):  # Limit pairs
                genuine_pairs.append((features[i], features[j]))
        
        # Impostor pairs (different subjects)
        for other_id in subject_ids:
            if other_id != subject_id:
                other_features = subject_features[other_id]
                for feat1 in features[:2]:  # Limit to avoid too many pairs
                    for feat2 in other_features[:2]:
                        impostor_pairs.append((feat1, feat2))
    
    if len(genuine_pairs) > 0 and len(impostor_pairs) > 0:
        print(f"Genuine pairs: {len(genuine_pairs)}")
        print(f"Impostor pairs: {len(impostor_pairs)}")
        
        # Evaluate with different distance metrics
        for metric in ['euclidean', 'hamming', 'cosine']:
            print(f"\n--- Evaluation using {metric.upper()} distance ---")
            metrics = evaluator.evaluate_system(
                genuine_pairs, impostor_pairs, distance_metric=metric
            )
            
            print(f"  Threshold: {metrics['threshold']:.4f}")
            print(f"  FAR (False Acceptance Rate): {metrics['FAR']:.4f}")
            print(f"  FRR (False Rejection Rate): {metrics['FRR']:.4f}")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  EER (Equal Error Rate): {metrics['EER']:.4f}")
    else:
        print("Insufficient data for evaluation")
    
    # Visualization
    print("\n" + "=" * 70)
    print("Visualization")
    print("=" * 70)
    
    if len(all_processed) > 0:
        # Display sample faces
        print("\nDisplaying sample processed faces...")
        sample_faces = all_processed[:8]
        visualizer.display_images(sample_faces, cols=4)
        
        # Display eigenfaces
        print("\nDisplaying eigenfaces...")
        eigenfaces = pca_extractor.get_eigenfaces(n_faces=10)
        visualizer.display_eigenfaces(eigenfaces)
        
        # Display mean face
        print("\nDisplaying mean face...")
        mean_face = pca_extractor.get_mean_face()
        visualizer.display_image(mean_face, "Mean Face")
        
        # Plot explained variance
        print("\nPlotting explained variance...")
        visualizer.plot_explained_variance(explained_var)
    
    print("\n" + "=" * 70)
    print("Pipeline completed successfully!")
    print("=" * 70)
    print("\nTo use the Streamlit UI, run: streamlit run ui/app.py")
    print("For more information, see README.md")


if __name__ == "__main__":
    main()


