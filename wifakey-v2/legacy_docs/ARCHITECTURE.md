# System Architecture Documentation

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    BIOMETRIC ENCRYPTION SYSTEM                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
        ┌─────────────────────────────────────┐
        │      Image Acquisition Module       │
        │  (Load face images from dataset)    │
        └──────────────┬──────────────────────┘
                       │
                       ▼
        ┌─────────────────────────────────────┐
        │      Preprocessing Module           │
        │  • Grayscale Conversion             │
        │  • Resizing                         │
        │  • Gaussian Blur                    │
        │  • Histogram Equalization           │
        │  • Normalization                    │
        └──────────────┬──────────────────────┘
                       │
                       ▼
        ┌─────────────────────────────────────┐
        │      Segmentation Module            │
        │  • Haar Cascade Face Detection      │
        │  • Face Region Extraction           │
        │  • Size Normalization               │
        └──────────────┬──────────────────────┘
                       │
                       ▼
        ┌─────────────────────────────────────┐
        │   Feature Extraction Module         │
        │  • PCA Training (Eigenfaces)        │
        │  • Feature Projection                │
        │  • Feature Vector Generation        │
        └──────────────┬──────────────────────┘
                       │
                       ▼
        ┌─────────────────────────────────────┐
        │     Key Generation Module           │
        │  • Feature Quantization             │
        │  • Binary Conversion                │
        │  • SHA-256 Hashing                  │
        │  • Key Extraction (256-bit)         │
        └──────────────┬──────────────────────┘
                       │
                       ▼
        ┌─────────────────────────────────────┐
        │      Encryption Module               │
        │  • AES-256 Encryption               │
        │  • CBC Mode                         │
        │  • IV Generation                    │
        │  • PKCS7 Padding                   │
        └──────────────┬──────────────────────┘
                       │
                       ▼
        ┌─────────────────────────────────────┐
        │     Evaluation Module               │
        │  • Distance Calculation            │
        │  • FAR/FRR Metrics                 │
        │  • Accuracy Computation            │
        │  • EER Calculation                  │
        └─────────────────────────────────────┘
```

## Detailed Module Architecture

### 1. Preprocessing Module

```
Input: Raw Face Image (BGR/RGB)
  │
  ├─→ Grayscale Conversion
  │     └─→ Single Channel (Intensity)
  │
  ├─→ Resize to 100×100
  │     └─→ INTER_AREA Interpolation
  │
  ├─→ Gaussian Blur
  │     └─→ Kernel (5,5), σ=1.0
  │
  ├─→ Histogram Equalization
  │     └─→ Contrast Enhancement
  │
  └─→ Normalization
        └─→ Min-Max to [0, 1]
        
Output: Preprocessed Image (100×100, normalized)
```

### 2. Segmentation Module

```
Input: Preprocessed Image
  │
  ├─→ Convert to Grayscale (if needed)
  │
  ├─→ Haar Cascade Detection
  │     ├─→ Scale Factor: 1.1
  │     ├─→ Min Neighbors: 5
  │     └─→ Min Size: 30×30
  │
  ├─→ Extract Largest Face
  │     └─→ Bounding Box (x, y, w, h)
  │
  └─→ Crop and Resize
        └─→ Target Size: 100×100
        
Output: Face Region (100×100)
```

### 3. Feature Extraction Module

#### Training Phase:
```
Input: Training Face Images (N images)
  │
  ├─→ Flatten Each Image
  │     └─→ 100×100 → 10,000 dimensions
  │
  ├─→ Stack into Matrix
  │     └─→ Shape: (N, 10,000)
  │
  ├─→ Compute Mean Face
  │     └─→ Average across all images
  │
  ├─→ Apply PCA
  │     ├─→ Compute Covariance Matrix
  │     ├─→ Eigenvalue Decomposition
  │     └─→ Select Top 50 Components
  │
  └─→ Store Model
        ├─→ Mean Face
        ├─→ Eigenfaces (50 components)
        └─→ Transformation Matrix
        
Output: Trained PCA Model
```

#### Feature Extraction Phase:
```
Input: New Face Image
  │
  ├─→ Preprocess
  │     └─→ 100×100 normalized
  │
  ├─→ Flatten
  │     └─→ 10,000 dimensions
  │
  ├─→ Subtract Mean Face
  │
  ├─→ Project onto PCA Space
  │     └─→ Matrix Multiplication
  │
  └─→ Extract Feature Vector
        └─→ 50 dimensions
        
Output: Feature Vector (50 dimensions)
```

### 4. Key Generation Module

```
Input: Feature Vector (50 dimensions)
  │
  ├─→ Quantization
  │     ├─→ Uniform: Map to [0, 255]
  │     └─→ Adaptive: Z-score + Map
  │
  ├─→ Convert to Binary
  │     └─→ Each value → 8 bits
  │     └─→ Total: 50 × 8 = 400 bits
  │
  ├─→ Concatenate Binary String
  │
  ├─→ SHA-256 Hashing
  │     └─→ 256-bit hash
  │
  └─→ Extract Key
        └─→ 256 bits (32 bytes)
        
Output: Cryptographic Key (256 bits)
```

### 5. Encryption Module

```
Input: Plaintext + Biometric Key
  │
  ├─→ Generate Random IV
  │     └─→ 16 bytes
  │
  ├─→ Pad Plaintext
  │     └─→ PKCS7 to block size (16 bytes)
  │
  ├─→ AES-256 Encryption
  │     ├─→ Key: 32 bytes (256 bits)
  │     ├─→ Mode: CBC
  │     └─→ Encrypt Block by Block
  │
  └─→ Output
        ├─→ Ciphertext
        └─→ IV
        
Output: Encrypted Data + IV
```

### 6. Evaluation Module

```
Input: Feature Pairs (Genuine + Impostor)
  │
  ├─→ Compute Distances
  │     ├─→ Euclidean Distance
  │     ├─→ Hamming Distance
  │     └─→ Cosine Distance
  │
  ├─→ Find Optimal Threshold
  │     └─→ Minimize |FAR - FRR|
  │
  ├─→ Calculate Metrics
  │     ├─→ FAR = False Acceptances / Total Impostors
  │     ├─→ FRR = False Rejections / Total Genuine
  │     ├─→ Accuracy = Correct / Total
  │     └─→ EER = (FAR + FRR) / 2 at EER point
  │
  └─→ Generate Reports
        ├─→ Performance Metrics
        ├─→ ROC Curve
        └─→ Score Distribution
        
Output: Evaluation Results
```

## Data Flow Diagram

```
┌──────────┐
│ Raw Image│
└────┬─────┘
     │
     ▼
┌──────────────┐     ┌──────────────┐
│ Preprocessing│────▶│ Segmentation │
└──────────────┘     └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │   PCA Model  │◀─── Training Phase
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │   Features   │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │     Key      │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │  Encryption  │
                    └──────────────┘
```

## Component Interactions

```
┌─────────────────────────────────────────────────────────┐
│                    Main Pipeline                         │
├─────────────────────────────────────────────────────────┤
│                                                           │
│  1. DataLoader.load_images()                             │
│     └─→ Returns: List of (filepath, image)              │
│                                                           │
│  2. FaceDetector.detect_and_extract()                   │
│     └─→ Returns: Face region (100×100)                  │
│                                                           │
│  3. Preprocessor.preprocess()                            │
│     └─→ Returns: Preprocessed image                      │
│                                                           │
│  4. PCAExtractor.fit() [Training]                       │
│     └─→ Returns: Trained model                           │
│                                                           │
│  5. PCAExtractor.transform_single() [Testing]            │
│     └─→ Returns: Feature vector (50 dims)                │
│                                                           │
│  6. BiometricKeyGenerator.generate_key()                │
│     └─→ Returns: Cryptographic key (256 bits)          │
│                                                           │
│  7. AESEncryptor.encrypt()                               │
│     └─→ Returns: (Ciphertext, IV)                        │
│                                                           │
│  8. PerformanceEvaluator.evaluate_system()              │
│     └─→ Returns: Metrics (FAR, FRR, Accuracy, EER)      │
│                                                           │
└─────────────────────────────────────────────────────────┘
```

## File Structure

```
project/
│
├── preprocessing/
│   ├── __init__.py
│   └── preprocessor.py          # Image preprocessing functions
│
├── segmentation/
│   ├── __init__.py
│   └── face_detector.py          # Haar Cascade face detection
│
├── feature_extraction/
│   ├── __init__.py
│   └── pca_extractor.py          # PCA feature extraction
│
├── key_generation/
│   ├── __init__.py
│   └── key_generator.py          # Biometric key generation
│
├── encryption/
│   ├── __init__.py
│   └── crypto.py                # AES encryption/decryption
│
├── evaluation/
│   ├── __init__.py
│   └── metrics.py                # Performance evaluation
│
├── utils/
│   ├── __init__.py
│   ├── data_loader.py            # Dataset loading
│   └── visualization.py          # Plotting utilities
│
├── ui/
│   └── app.py                    # Streamlit interface
│
├── data/                          # Dataset directory
│
└── main.py                        # Main pipeline
```

## Key Design Decisions

1. **Modular Architecture**: Each module is independent and can be tested separately
2. **Classical Methods**: No deep learning for accessibility and interpretability
3. **Fixed Dimensions**: Standardized 100×100 face size for consistency
4. **PCA Components**: 50 components balance information and efficiency
5. **Key Length**: 256 bits for strong security (AES-256)
6. **Quantization**: 8 bits per feature for good granularity
7. **Hashing**: SHA-256 ensures cryptographic security

## Performance Characteristics

- **Preprocessing**: ~10ms per image
- **Face Detection**: ~50ms per image
- **Feature Extraction**: ~5ms per image (after training)
- **Key Generation**: ~1ms per image
- **Encryption**: ~2ms per message
- **Total Pipeline**: ~70ms per image

## Scalability Considerations

- **Training**: O(n²) for PCA on n images
- **Feature Extraction**: O(d) where d is image dimensions
- **Key Generation**: O(k) where k is feature dimensions
- **Matching**: O(k) for distance computation

---

**Architecture Version**: 1.0
**Last Updated**: [Current Date]


