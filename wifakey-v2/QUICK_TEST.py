"""
Quick test to verify everything is working.
"""

print("=" * 70)
print("Quick System Test")
print("=" * 70)

# Test 1: Imports
print("\n[1/5] Testing imports...")
try:
    from pipeline_end_to_end import BiometricKeyPipeline
    from utils.dataset_preparation import DatasetPreparation
    from feature_extraction.pca_model import PCAModel
    from key_generation.key_generator import BiometricKeyGenerator
    from encryption.crypto import AESEncryptor
    print("  [OK] All imports successful")
except Exception as e:
    print(f"  [FAIL] Import error: {e}")
    exit(1)

# Test 2: Dataset loading
print("\n[2/5] Testing dataset loading...")
try:
    prep = DatasetPreparation()
    images = prep.load_dataset('orl')
    print(f"  [OK] Loaded {len(images)} images from ORL dataset")
    if len(images) == 0:
        print("  [WARN] No images found! Check data/orl_faces/")
except Exception as e:
    print(f"  [FAIL] Dataset loading error: {e}")
    exit(1)

# Test 3: Directory structure
print("\n[3/5] Checking directory structure...")
from pathlib import Path
dirs = ['models', 'output', 'data/orl_faces']
all_ok = True
for d in dirs:
    if Path(d).exists():
        print(f"  [OK] {d}/ exists")
    else:
        print(f"  [WARN] {d}/ missing (will be created)")
        Path(d).mkdir(parents=True, exist_ok=True)
        all_ok = False

# Test 4: Pipeline initialization
print("\n[4/5] Testing pipeline initialization...")
try:
    pipeline = BiometricKeyPipeline()
    print("  [OK] Pipeline initialized successfully")
except Exception as e:
    print(f"  [FAIL] Pipeline initialization error: {e}")
    exit(1)

# Test 5: Quick dataset preparation
print("\n[5/5] Testing dataset preparation...")
try:
    train_images, test_images, metadata = pipeline.prepare_dataset('orl', train_ratio=0.8)
    print(f"  [OK] Dataset prepared: {len(train_images)} train, {len(test_images)} test")
except Exception as e:
    print(f"  [FAIL] Dataset preparation error: {e}")
    exit(1)

print("\n" + "=" * 70)
print("All Tests Passed! System is ready to run.")
print("=" * 70)
print("\nNext steps:")
print("  1. Run full pipeline: python run_full_pipeline.py")
print("  2. Or train models: python train_models.py --model pca --dataset orl")
print("  3. Or use Streamlit UI: streamlit run ui/app.py")
print("=" * 70)


