"""
Run pipeline with all available datasets.
"""

from pipeline_end_to_end import BiometricKeyPipeline
from pathlib import Path
import sys


def main():
    """Run pipeline with all datasets."""
    print("=" * 70)
    print("Running Pipeline with All Available Datasets")
    print("=" * 70)
    
    # Initialize pipeline
    pipeline = BiometricKeyPipeline(
        data_dir="data",
        models_dir="models",
        random_seed=42
    )
    
    # Available datasets
    datasets = ['orl', 'lfw']  # Add 'casia' if available
    
    # Check which datasets are available
    available_datasets = []
    for dataset_name in datasets:
        try:
            prep = pipeline.dataset_prep
            if dataset_name == 'orl':
                path = prep.prepare_orl_dataset()
            elif dataset_name == 'lfw':
                path = Path("data/lfw")
            elif dataset_name == 'casia':
                path = Path("data/Casia")
            else:
                continue
            
            if path and Path(path).exists():
                # Quick check for images
                images = list(Path(path).rglob("*.jpg")) + list(Path(path).rglob("*.pgm")) + \
                        list(Path(path).rglob("*.png"))
                if len(images) > 0:
                    available_datasets.append((dataset_name, len(images)))
        except:
            pass
    
    print(f"\nAvailable datasets: {len(available_datasets)}")
    for name, count in available_datasets:
        print(f"  - {name.upper()}: {count} images")
    
    if len(available_datasets) == 0:
        print("\n[!] No datasets found!")
        return
    
    # Use the largest dataset (or ORL if available)
    if 'orl' in [d[0] for d in available_datasets]:
        dataset_name = 'orl'
    else:
        dataset_name = available_datasets[0][0]
    
    print(f"\nUsing dataset: {dataset_name.upper()}")
    
    # Step 1: Prepare dataset
    print("\n[STEP 1] Preparing dataset...")
    train_images, test_images, metadata = pipeline.prepare_dataset(
        dataset_name=dataset_name,
        train_ratio=0.8
    )
    
    # Step 2: Train PCA model
    print("\n[STEP 2] Training PCA model...")
    pipeline.train_pca_model(train_images, n_components=50, save=True)
    
    # Step 3: Test pipeline
    print("\n[STEP 3] Testing pipeline...")
    test_results = pipeline.test_pipeline(test_images, num_samples=min(10, len(test_images)), model_type='pca')
    pipeline.save_results(test_results, "output/test_results.json")
    
    # Step 4: Generate sample key
    print("\n[STEP 4] Generating sample key...")
    if len(test_images) > 0:
        sample_image = test_images[0]
        try:
            key, metadata = pipeline.generate_key_from_image(
                sample_image[0],
                model_type='pca',
                quantization_method='uniform'
            )
            print(f"\n[OK] Sample Key:")
            print(f"  Key (hex): {key.hex()[:64]}...")
            print(f"  Length: {len(key)} bytes ({len(key)*8} bits)")
            print(f"  Entropy: {metadata['key_entropy']:.2f} bits")
        except Exception as e:
            print(f"  [FAIL] Error: {e}")
    
    # Step 5: Demonstrate encryption
    print("\n[STEP 5] Demonstrating encryption...")
    if len(test_images) > 0:
        try:
            from encryption.crypto import AESEncryptor
            
            sample_image = test_images[0]
            key, _ = pipeline.generate_key_from_image(sample_image[0], model_type='pca')
            
            encryptor = AESEncryptor(key)
            message = "Hello, WiFaKey Biometric Encryption!"
            ciphertext, iv = encryptor.encrypt(message)
            
            print(f"  Original: {message}")
            print(f"  Ciphertext (hex): {ciphertext.hex()[:64]}...")
            
            decrypted = encryptor.decrypt(ciphertext, iv)
            print(f"  Decrypted: {decrypted.decode('utf-8')}")
            
            if decrypted.decode('utf-8') == message:
                print("  [OK] Encryption/Decryption successful!")
        except Exception as e:
            print(f"  [FAIL] Error: {e}")
    
    print("\n" + "=" * 70)
    print("Pipeline Complete!")
    print("=" * 70)
    print(f"\nDataset used: {dataset_name.upper()}")
    print(f"Training images: {len(train_images)}")
    print(f"Test images: {len(test_images)}")
    print("\nResults saved in 'output/' directory")
    print("Models saved in 'models/' directory")


if __name__ == "__main__":
    Path("output").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    main()


