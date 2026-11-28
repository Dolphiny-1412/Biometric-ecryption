# AI Models for Biometric Encryption

This document describes the AI/ML components for face feature extraction.

## Overview

The project includes two feature extraction approaches:

1. **PCA Model** (Classical) - Main implementation
2. **CNN Model** (Optional) - For comparison and advanced features

---

## 1. Dataset Preparation

### Setup

```python
from utils.dataset_preparation import DatasetPreparation

# Initialize
prep = DatasetPreparation(data_dir="data", random_seed=42)

# Prepare ORL dataset
train_images, test_images, metadata = prep.get_train_test_split('orl', train_ratio=0.8)
```

### Supported Datasets

- **ORL Face Dataset**: Place in `data/orl_faces/`
- **LFW Dataset**: Instructions provided (manual download)
- **Custom Dataset**: Place images in `data/images/`

### Features

- Automatic preprocessing (grayscale, resize, normalize)
- Train/test split with stratification
- Metadata CSV generation
- Reproducible with random seed

---

## 2. PCA Model (Main)

### Training

```python
from feature_extraction.pca_model import PCAModel
from utils.dataset_preparation import DatasetPreparation

# Prepare data
prep = DatasetPreparation()
train_images, _, _ = prep.get_train_test_split('orl')
train_imgs = [img for _, img, _ in train_images]

# Train PCA
pca_model = PCAModel(n_components=50)
pca_model.train_pca(train_imgs)

# Save model
pca_model.save_pca_model("models/pca_model.pkl")
```

### Feature Extraction

```python
# Load model
pca_model = PCAModel()
pca_model.load_pca_model("models/pca_model.pkl")

# Extract features
features = pca_model.extract_features(image)
```

### Visualization

```python
# Visualize eigenfaces
pca_model.visualize_eigenfaces(n_faces=10, save_path="eigenfaces.png")
```

---

## 3. CNN Model (Optional)

### Requirements

```bash
pip install torch torchvision
```

### Training

```python
from feature_extraction.cnn_model import CNNFeatureExtractor, FaceDataset
from torch.utils.data import DataLoader

# Prepare data
prep = DatasetPreparation()
train_images, _, _ = prep.get_train_test_split('orl')
train_imgs = [img for _, img, _ in train_images]
train_labels = [hash(subj_id) % 1000 for _, _, subj_id in train_images]

# Create dataset
train_dataset = FaceDataset(train_imgs, train_labels, augment=True)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Train CNN
cnn_extractor = CNNFeatureExtractor(embedding_dim=128)
cnn_extractor.train_model(train_loader, epochs=20, learning_rate=0.001)

# Save model
cnn_extractor.save_model("models/cnn_model.pth")
```

### Feature Extraction

```python
# Load model
cnn_extractor = CNNFeatureExtractor()
cnn_extractor.load_model("models/cnn_model.pth")

# Extract features
features = cnn_extractor.extract_embedding(image)
```

---

## 4. Complete Training Pipeline

### Command Line

```bash
# Train PCA only
python train_models.py --model pca --dataset orl --n_components 50

# Train CNN only
python train_models.py --model cnn --dataset orl --embedding_dim 128 --epochs 20

# Train both
python train_models.py --model both --dataset orl
```

### Python Script

```python
from train_models import train_pca_model, train_cnn_model

# Train PCA
pca_model = train_pca_model(
    dataset_name='orl',
    n_components=50,
    train_ratio=0.8,
    save_path="models/pca_model.pkl"
)

# Train CNN (optional)
cnn_model = train_cnn_model(
    dataset_name='orl',
    embedding_dim=128,
    epochs=20,
    save_path="models/cnn_model.pth"
)
```

---

## 5. Integration with Key Generation

Both models output feature vectors that can be used for key generation:

```python
from key_generation import BiometricKeyGenerator

# Extract features (PCA or CNN)
features = pca_model.extract_features(image)
# or
features = cnn_extractor.extract_embedding(image)

# Generate key
key_generator = BiometricKeyGenerator(key_length=256)
key = key_generator.generate_key(features, method='uniform')
```

---

## 6. Model Comparison

| Aspect | PCA Model | CNN Model |
|-------|-----------|-----------|
| **Type** | Classical | Deep Learning |
| **Training Time** | Fast (seconds) | Slow (minutes) |
| **Feature Dimension** | 50 (configurable) | 128 (configurable) |
| **Dataset Size** | Small-medium | Medium-large |
| **Hardware** | CPU | GPU recommended |
| **Interpretability** | High (eigenfaces) | Low (black box) |
| **Performance** | Good | Better (with data) |

### When to Use Which?

- **PCA**: Educational, interpretable, fast, works with small datasets
- **CNN**: Better performance, handles variations, requires more data

---

## 7. File Structure

```
feature_extraction/
├── pca_extractor.py      # Original PCA (integrated with main pipeline)
├── pca_model.py          # Enhanced PCA (standalone, dataset-agnostic)
└── cnn_model.py         # Optional CNN model

utils/
└── dataset_preparation.py # Dataset download and preparation

train_models.py          # Complete training pipeline
```

---

## 8. Example Workflow

```python
# 1. Prepare dataset
from utils.dataset_preparation import DatasetPreparation
prep = DatasetPreparation()
train_images, test_images, metadata = prep.get_train_test_split('orl')

# 2. Train PCA model
from feature_extraction.pca_model import PCAModel
train_imgs = [img for _, img, _ in train_images]
pca_model = PCAModel(n_components=50)
pca_model.train_pca(train_imgs)
pca_model.save_pca_model("models/pca_model.pkl")

# 3. Extract features
test_imgs = [img for _, img, _ in test_images]
test_features = pca_model.extract_features_batch(test_imgs)

# 4. Generate keys
from key_generation import BiometricKeyGenerator
key_generator = BiometricKeyGenerator(key_length=256)
keys = [key_generator.generate_key(feat) for feat in test_features]

# 5. Use for encryption
from encryption import AESEncryptor
encryptor = AESEncryptor(keys[0])
ciphertext, iv = encryptor.encrypt("Secret message")
```

---

## 9. Troubleshooting

### PCA Model
- **Error: "PCA model must be trained"**: Train the model first
- **Low variance explained**: Increase n_components
- **Memory error**: Reduce dataset size or image dimensions

### CNN Model
- **PyTorch not found**: Install with `pip install torch torchvision`
- **CUDA out of memory**: Reduce batch size or use CPU
- **Slow training**: Use GPU or reduce epochs

### Dataset
- **No images found**: Check dataset path and file extensions
- **Preprocessing errors**: Ensure images are valid and readable

---

## 10. Next Steps

1. **Train Models**: Use `train_models.py` or individual scripts
2. **Evaluate**: Compare PCA vs CNN performance
3. **Generate Keys**: Use features for key generation
4. **Encrypt**: Use keys for AES encryption
5. **Evaluate System**: Calculate FAR, FRR, accuracy

---

**Note**: The PCA model is the main implementation and is fully integrated with the main pipeline. The CNN model is optional and provided for comparison and advanced use cases.


