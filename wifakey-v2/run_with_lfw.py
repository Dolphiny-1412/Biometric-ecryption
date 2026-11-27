"""
Run pipeline with LFW dataset (larger dataset for better results).
"""

from pipeline_end_to_end import BiometricKeyPipeline
from pathlib import Path


def main():
    """Run pipeline with LFW dataset."""
    print("=" * 70)
    print("Running Pipeline with LFW Dataset")
    print("=" * 70)
    
    # Initialize pipeline
    pipeline = BiometricKeyPipeline(
        data_dir="data",
        models_dir="models",
        random_seed=42
    )
    
    # Step 1: Prepare LFW dataset
    print("\n[STEP 1] Preparing LFW dataset...")
    print("Note: LFW is large (13,233 images), this may take a moment...")
    
    try:
        train_images, test_images, metadata = pipeline.prepare_dataset(
            dataset_name='lfw',
            train_ratio=0.8
        )
        
        print(f"[OK] LFW dataset prepared:")
        print(f"  Training: {len(train_images)} images")
        print(f"  Testing: {len(test_images)} images")
        
        # Step 2: Train PCA model (with more components for larger dataset)
        print("\n[STEP 2] Training PCA model...")
        print("Note: Training on large dataset may take a few minutes...")
        
        pipeline.train_pca_model(train_images, n_components=100, save=True)
        
        # Step 3: Test on smaller sample (LFW is large)
        print("\n[STEP 3] Testing pipeline on sample images...")
        test_results = pipeline.test_pipeline(
            test_images, 
            num_samples=min(20, len(test_images)), 
            model_type='pca'
        )
        pipeline.save_results(test_results, "output/test_results_lfw.json")
        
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
                print(f"\n[OK] Sample Key Generated:")
                print(f"  Key (hex): {key.hex()[:64]}...")
                print(f"  Length: {len(key)} bytes ({len(key)*8} bits)")
                print(f"  Entropy: {metadata['key_entropy']:.2f} bits")
            except Exception as e:
                print(f"  [FAIL] Error: {e}")
        
        print("\n" + "=" * 70)
        print("LFW Pipeline Complete!")
        print("=" * 70)
        print(f"\nDataset: LFW")
        print(f"Training images: {len(train_images)}")
        print(f"Test images: {len(test_images)}")
        print("\nResults saved in 'output/' directory")
        print("Models saved in 'models/' directory")
        
    except Exception as e:
        print(f"\n[FAIL] Error: {e}")
        print("\nFalling back to ORL dataset...")
        
        # Fallback to ORL
        train_images, test_images, metadata = pipeline.prepare_dataset('orl', train_ratio=0.8)
        pipeline.train_pca_model(train_images, n_components=50, save=True)
        print("[OK] Trained on ORL dataset instead")


if __name__ == "__main__":
    Path("output").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    main()


