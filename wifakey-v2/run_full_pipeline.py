"""
Simplified Full Pipeline Runner
Easy-to-use script for complete end-to-end execution.
"""

from pipeline_end_to_end import BiometricKeyPipeline
from pathlib import Path


def main():
    """Run complete pipeline with default settings."""
    print("=" * 70)
    print("WiFaKey-Inspired Biometric Key Generation Pipeline")
    print("Complete End-to-End Execution")
    print("=" * 70)
    
    # Initialize pipeline
    pipeline = BiometricKeyPipeline(
        data_dir="data",
        models_dir="models",
        random_seed=42
    )
    
    # Step 1: Prepare dataset
    print("\n[STEP 1] Preparing dataset...")
    train_images, test_images, metadata = pipeline.prepare_dataset(
        dataset_name='orl',
        train_ratio=0.8
    )
    
    # Step 2: Train PCA model
    print("\n[STEP 2] Training PCA model...")
    pipeline.train_pca_model(train_images, n_components=50, save=True)
    
    # Step 3: Test pipeline on sample images
    print("\n[STEP 3] Testing pipeline on sample images...")
    test_results = pipeline.test_pipeline(test_images, num_samples=10, model_type='pca')
    pipeline.save_results(test_results, "output/test_results.json")
    
    # Step 4: Generate keys from test images
    print("\n[STEP 4] Generating keys from test images...")
    if len(test_images) > 0:
        sample_image = test_images[0]
        image_path = sample_image[0]
        
        try:
            key, metadata = pipeline.generate_key_from_image(
                image_path,
                model_type='pca',
                quantization_method='uniform'
            )
            
            print(f"\n[OK] Sample Key Generation:")
            print(f"  Image: {Path(image_path).name}")
            print(f"  Key (hex): {key.hex()[:64]}...")
            print(f"  Key length: {len(key)} bytes ({len(key)*8} bits)")
            print(f"  Entropy: {metadata['key_entropy']:.2f} bits")
            
            # Save key metadata
            pipeline.save_results({'sample_key': metadata}, "output/sample_key.json")
            
        except Exception as e:
            print(f"✗ Error generating key: {e}")
    
    # Step 5: Compare keys (if multiple images available)
    print("\n[STEP 5] Key comparison analysis...")
    if len(test_images) >= 2:
        sample_paths = [img[0] for img in test_images[:3]]  # Compare first 3
        comparison = pipeline.compare_keys(sample_paths, model_type='pca')
        pipeline.save_results(comparison, "output/key_comparison.json")
    
    # Step 6: Demonstrate encryption
    print("\n[STEP 6] Demonstrating encryption with biometric key...")
    if len(test_images) > 0:
        try:
            from encryption.crypto import AESEncryptor
            
            sample_image = test_images[0]
            key, _ = pipeline.generate_key_from_image(sample_image[0], model_type='pca')
            
            # Encrypt message
            encryptor = AESEncryptor(key)
            message = "Hello, WiFaKey Biometric Encryption!"
            ciphertext, iv = encryptor.encrypt(message)
            
            print(f"  Original message: {message}")
            print(f"  Ciphertext (hex): {ciphertext.hex()[:64]}...")
            
            # Decrypt
            decrypted = encryptor.decrypt(ciphertext, iv)
            print(f"  Decrypted message: {decrypted.decode('utf-8')}")
            
            if decrypted.decode('utf-8') == message:
                print("  [OK] Encryption/Decryption successful!")
            else:
                print("  [FAIL] Encryption/Decryption failed!")
                
        except Exception as e:
            print(f"  [FAIL] Error: {e}")
    
    print("\n" + "=" * 70)
    print("Pipeline Execution Complete!")
    print("=" * 70)
    print("\nResults saved in 'output/' directory")
    print("Models saved in 'models/' directory")


if __name__ == "__main__":
    # Create output directory
    Path("output").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    
    main()

