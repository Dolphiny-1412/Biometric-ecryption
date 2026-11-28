# Complete Integration Guide: End-to-End Pipeline

## Overview

This guide shows how to use the complete end-to-end pipeline that integrates:
- Dataset preparation
- Feature extraction (PCA/CNN)
- Biometric key generation
- Encryption/decryption
- Testing and verification

---

## Quick Start

### Option 1: Simple Pipeline Runner

```bash
python run_full_pipeline.py
```

This runs the complete pipeline with default settings:
1. Prepares ORL dataset
2. Trains PCA model
3. Tests on sample images
4. Generates keys
5. Demonstrates encryption

### Option 2: Custom Pipeline

```bash
python pipeline_end_to_end.py --train --test --dataset orl --model pca
```

### Option 3: Python Script

```python
from pipeline_end_to_end import BiometricKeyPipeline

# Initialize
pipeline = BiometricKeyPipeline()

# Prepare dataset
train_images, test_images, _ = pipeline.prepare_dataset('orl')

# Train model
pipeline.train_pca_model(train_images, n_components=50)

# Generate key from image
key, metadata = pipeline.generate_key_from_image('path/to/face.jpg')
```

---

## Complete Workflow

### 1. Dataset Preparation

```python
from pipeline_end_to_end import BiometricKeyPipeline

pipeline = BiometricKeyPipeline()
train_images, test_images, metadata = pipeline.prepare_dataset(
    dataset_name='orl',  # or 'lfw' or 'custom'
    train_ratio=0.8
)
```

**What it does:**
- Loads and preprocesses images
- Splits into train/test sets
- Saves metadata CSV
- Returns organized image lists

---

### 2. Model Training

#### PCA Model (Main)

```python
# Train PCA
pipeline.train_pca_model(
    train_images,
    n_components=50,
    save=True
)
```

**Output:**
- Trained PCA model saved to `models/pca_model.pkl`
- Eigenfaces visualization saved to `models/eigenfaces.png`

#### CNN Model (Optional)

```python
# Train CNN
pipeline.train_cnn_model(
    train_images,
    embedding_dim=128,
    epochs=20,
    save=True
)
```

**Output:**
- Trained CNN model saved to `models/cnn_model.pth`

---

### 3. Key Generation from Image

```python
# Generate key from single image
key, metadata = pipeline.generate_key_from_image(
    image_path='data/orl_faces/s1/1.pgm',
    model_type='pca',  # or 'cnn'
    quantization_method='uniform'  # or 'adaptive'
)

print(f"Key: {key.hex()}")
print(f"Entropy: {metadata['key_entropy']:.2f} bits")
```

**Pipeline Steps:**
1. Load image
2. Detect face
3. Preprocess
4. Extract features
5. Generate key
6. Return key + metadata

---

### 4. Testing Pipeline

```python
# Test on sample images
results = pipeline.test_pipeline(
    test_images,
    num_samples=10,
    model_type='pca'
)

# Save results
pipeline.save_results(results, "test_results.json")
```

**Output:**
- Success/failure for each image
- Generated keys
- Metadata for each test

---

### 5. Key Comparison

```python
# Compare keys from multiple images
comparison = pipeline.compare_keys(
    image_paths=[
        'data/orl_faces/s1/1.pgm',
        'data/orl_faces/s1/2.pgm',  # Same person
        'data/orl_faces/s2/1.pgm'   # Different person
    ],
    model_type='pca'
)

# Results show:
# - Hamming distance between keys
# - Byte similarity
# - Whether keys match
```

**Use Cases:**
- Test key stability (same person → similar keys)
- Test key uniqueness (different person → different keys)

---

### 6. Encryption Integration

```python
from encryption.crypto import AESEncryptor

# Generate key from face
key, _ = pipeline.generate_key_from_image('face.jpg', model_type='pca')

# Encrypt message
encryptor = AESEncryptor(key)
message = "Secret message"
ciphertext, iv = encryptor.encrypt(message)

# Decrypt
decrypted = encryptor.decrypt(ciphertext, iv)
print(decrypted.decode('utf-8'))
```

---

## Command-Line Interface

### Full Training and Testing

```bash
# Train PCA and test
python pipeline_end_to_end.py \
    --dataset orl \
    --model pca \
    --train \
    --test \
    --n-components 50
```

### Generate Key from Image

```bash
python pipeline_end_to_end.py \
    --generate-key path/to/face.jpg \
    --model pca
```

### Compare Keys

```bash
python pipeline_end_to_end.py \
    --compare img1.jpg img2.jpg img3.jpg \
    --model pca
```

### Train Both Models

```bash
python pipeline_end_to_end.py \
    --dataset orl \
    --model both \
    --train \
    --n-components 50 \
    --embedding-dim 128 \
    --epochs 20
```

---

## Output Files

After running the pipeline, you'll have:

### Models
- `models/pca_model.pkl` - Trained PCA model
- `models/cnn_model.pth` - Trained CNN model (if trained)
- `models/eigenfaces.png` - Eigenfaces visualization

### Results
- `output/test_results.json` - Test results
- `output/sample_key.json` - Sample key generation
- `output/key_comparison.json` - Key comparison analysis

### Metadata
- `data/orl_metadata.csv` - Dataset metadata

---

## Advanced Usage

### Custom Model Configuration

```python
pipeline = BiometricKeyPipeline(
    data_dir="custom_data",
    models_dir="custom_models",
    random_seed=42
)

# Train with custom parameters
pipeline.train_pca_model(
    train_images,
    n_components=100,  # More components
    save=True
)
```

### Batch Key Generation

```python
# Generate keys for multiple images
keys = []
for filepath, image, subject_id in test_images[:10]:
    try:
        key, metadata = pipeline.generate_key_from_image(filepath)
        keys.append((subject_id, key, metadata))
    except Exception as e:
        print(f"Error: {e}")
```

### Model Comparison

```python
# Compare PCA vs CNN
pca_key, _ = pipeline.generate_key_from_image('face.jpg', model_type='pca')
pipeline.load_model('cnn')
cnn_key, _ = pipeline.generate_key_from_image('face.jpg', model_type='cnn')

print(f"PCA key: {pca_key.hex()[:32]}...")
print(f"CNN key: {cnn_key.hex()[:32]}...")
```

---

## Integration with Existing Modules

The pipeline integrates seamlessly with existing modules:

```python
# Use pipeline for key generation
from pipeline_end_to_end import BiometricKeyPipeline
from encryption.crypto import AESEncryptor
from evaluation.metrics import PerformanceEvaluator

# Initialize
pipeline = BiometricKeyPipeline()
pipeline.load_model('pca')

# Generate key
key, _ = pipeline.generate_key_from_image('face.jpg')

# Encrypt
encryptor = AESEncryptor(key)
ciphertext, iv = encryptor.encrypt("Message")

# Evaluate (if you have feature pairs)
evaluator = PerformanceEvaluator()
# ... evaluation code
```

---

## Troubleshooting

### Model Not Found
```python
# Train model first
pipeline.train_pca_model(train_images)

# Or load existing model
pipeline.load_model('pca')
```

### No Face Detected
- Ensure images contain clear frontal faces
- Check image quality and lighting
- Try different face detection parameters

### Memory Issues
- Reduce number of PCA components
- Use smaller batch sizes for CNN
- Process images in batches

### Key Generation Fails
- Ensure model is trained/loaded
- Check image preprocessing
- Verify feature extraction works

---

## Complete Example

```python
from pipeline_end_to_end import BiometricKeyPipeline
from encryption.crypto import AESEncryptor

# 1. Initialize pipeline
pipeline = BiometricKeyPipeline()

# 2. Prepare dataset
train_images, test_images, _ = pipeline.prepare_dataset('orl')

# 3. Train PCA model
pipeline.train_pca_model(train_images, n_components=50)

# 4. Generate key from test image
key, metadata = pipeline.generate_key_from_image(
    test_images[0][0],
    model_type='pca'
)

# 5. Encrypt message
encryptor = AESEncryptor(key)
message = "Biometric encryption works!"
ciphertext, iv = encryptor.encrypt(message)

# 6. Decrypt
decrypted = encryptor.decrypt(ciphertext, iv)
print(decrypted.decode('utf-8'))

# 7. Test pipeline
results = pipeline.test_pipeline(test_images, num_samples=10)
pipeline.save_results(results, "results.json")

print("✓ Complete pipeline executed successfully!")
```

---

## Next Steps

1. **Run the pipeline**: `python run_full_pipeline.py`
2. **Review results**: Check `output/` directory
3. **Experiment**: Try different parameters
4. **Integrate**: Use in your main application
5. **Evaluate**: Calculate FAR/FRR metrics

---

**The pipeline is now fully integrated and ready to use!** 🚀


