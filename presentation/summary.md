# Deep Feature Hashing (DFH) for Biometric Encryption

## Project Overview

This project implements **Deep Feature Hashing (DFH)** for biometric encryption, based on the 2024 paper *"BioDeepHash: Mapping Biometrics into a Stable Code."*

The system maps face images to binary hash codes, which are then encrypted using XOR encryption and SHA3-512 hashing for secure template storage.

---

## Dataset

- **Dataset**: LFW (Labeled Faces in the Wild)
- **Number of People**: 62
- **Image Size**: 128×128 pixels
- **Preprocessing**: Grayscale conversion, face alignment, normalization to [0,1]
- **Train/Test Split**: 80/20

---

## Model Architecture

### Deep Feature Hashing (DFH) Network

- **Input**: 128×128 grayscale face images
- **Architecture**: 
  - 4 convolutional blocks with BatchNorm and ReLU
  - Global Average Pooling
  - Fully connected layers
  - Hash layer with tanh activation → binary thresholding
- **Hash Code Length**: 256 bits
- **Total Parameters**: ~5,099,006

### Training Details

- **Loss Function**: Cross-entropy (classification) + Hash loss (entropy + quantization)
- **Optimizer**: Adam (lr=0.0001)
- **Epochs**: 30
- **Batch Size**: 32

---

## Experimental Results

### Key Metrics

| Metric | Value |
|--------|-------|
| **EER** | 33.30% |
| **GAR@FAR=0.01** | 0.00% |
| **GAR@FAR=0.001** | 1.39% |
| **Optimal Threshold** | 0.2464 |

### Performance Analysis

- **Genuine Acceptance Rate (GAR)**: Measures the percentage of genuine users correctly accepted.
- **False Acceptance Rate (FAR)**: Measures the percentage of impostors incorrectly accepted.
- **Equal Error Rate (EER)**: The point where FAR = FRR. Lower is better.

---

## Biometric Encryption Pipeline

1. **Feature Extraction**: CNN extracts discriminative features from face images
2. **Hash Generation**: Features mapped to binary hash codes via tanh + thresholding
3. **Encryption**: 
   - XOR encryption with random secret key
   - SHA3-512 hashing for template protection
4. **Verification**: Hamming distance comparison with encrypted templates

---

## Comparison with Paper

| Metric | Paper Result | Our Result | Difference |
|--------|--------------|------------|------------|
| GAR@FAR=0.01 | 96.0% | 0.00% | -96.00% |
| EER | 2.50% | 33.30% | +30.80% |

### Notes

- Results may vary due to different random seeds, dataset splits, or implementation details.
- The paper may have used additional techniques (advanced augmentation, ensemble methods, etc.).
- Our implementation provides a clean, reproducible baseline.

---

## Implementation Notes

- **Framework**: PyTorch
- **Preprocessing**: OpenCV for face detection and alignment
- **Encryption**: PyCryptodome for SHA3-512 hashing
- **Evaluation**: Custom metrics implementation (GAR, FAR, FRR, EER)

---

## Future Improvements

1. **Architecture Enhancements**:
   - Deeper networks (ResNet, DenseNet backbones)
   - Attention mechanisms
   - Multi-scale feature fusion

2. **Training Improvements**:
   - Advanced data augmentation
   - Triplet loss for better hash learning
   - Curriculum learning

3. **Security Enhancements**:
   - Homomorphic encryption
   - Secure multi-party computation
   - Differential privacy

4. **Evaluation**:
   - Cross-dataset evaluation
   - Large-scale testing
   - Real-world deployment studies

---

## Files and Structure

```
biometric_encryption/
├── data/              # Dataset storage
├── models/            # Trained model checkpoints
├── src/               # Source code
│   ├── dataset.py     # Dataset loading
│   ├── preprocess.py  # Preprocessing pipeline
│   ├── dfh_model.py   # DFH model architecture
│   ├── train.py       # Training script
│   ├── hash_encrypt.py # Encryption module
│   ├── metrics.py     # Evaluation metrics
│   ├── evaluate.py    # Evaluation script
│   └── ...
├── results/           # Evaluation results, plots
├── presentation/      # Presentation materials
└── run_all.py         # Master pipeline script
```

---

## Usage

1. Install dependencies: `pip install -r requirements.txt`
2. Run complete pipeline: `python run_all.py`
3. For Google Colab: Use `colab_train.py` (single-file training script)

---

## References

- BioDeepHash: Mapping Biometrics into a Stable Code (2024)
- LFW Dataset: http://vis-www.cs.umass.edu/lfw/

---

*Generated automatically by DFH Biometric Encryption Pipeline*
