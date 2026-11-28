> **Read this first.** The current, measured work in this folder is `fuzzy/`, `demo/` and `results_fuzzy_v3.json`
> (face embedding + BCH fuzzy commitment). It is described in the repository's top-level README.
> The classical Haar/PCA pipeline described below is the earlier version: it does not reproduce a key across
> different photos of the same person, and the documents about it were moved to `legacy_docs/`.

# WiFaKey: Biometric Encryption System

A complete Python implementation of a biometric encryption system that generates cryptographic keys from face images using classical image processing techniques. Inspired by the 2024 research paper "WiFaKey: Generating Cryptographic Keys from Face in the Wild".

## Overview

This project implements a simplified, classical image-processing-based biometric encryption system that:

- Detects faces using Haar Cascade classifiers
- Extracts features using PCA (Eigenfaces)
- Generates cryptographic keys from biometric features
- Encrypts/decrypts data using AES encryption
- Evaluates system performance with FAR, FRR, and accuracy metrics

**Key Feature**: Uses only classical image processing techniques (no deep learning).

## Project Structure

```
Biometric Encryption 2.0/
├── preprocessing/          # Image preprocessing module
│   ├── __init__.py
│   └── preprocessor.py
├── segmentation/           # Face detection module
│   ├── __init__.py
│   └── face_detector.py
├── feature_extraction/     # PCA feature extraction
│   ├── __init__.py
│   └── pca_extractor.py
├── key_generation/         # Biometric key generation
│   ├── __init__.py
│   └── key_generator.py
├── encryption/             # AES encryption/decryption
│   ├── __init__.py
│   └── crypto.py
├── evaluation/             # Performance metrics
│   ├── __init__.py
│   └── metrics.py
├── utils/                  # Utility functions
│   ├── __init__.py
│   ├── visualization.py
│   └── data_loader.py
├── ui/                     # Streamlit interface
│   └── app.py
├── data/                   # Dataset directory
├── main.py                 # Main pipeline
├── requirements.txt        # Dependencies
└── README.md
```

## Installation

1. **Clone or download the project**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Prepare your dataset**:
   - Place face images in the `data/` directory
   - For ORL dataset: organize as `data/orl_faces/s1/`, `s2/`, etc.
   - For custom dataset: place images in `data/images/` or `data/`

## Usage

### Quick Start - Full Pipeline

Run the complete end-to-end pipeline:

```bash
python run_full_pipeline.py
```

This executes:
1. Dataset preparation
2. Model training (PCA)
3. Key generation
4. Testing and verification
5. Encryption demonstration

### Command Line Interface

Run the original pipeline:

```bash
python main.py
```

### Advanced Pipeline

For more control:

```bash
python pipeline_end_to_end.py --train --test --dataset orl --model pca
```

This will:
1. Load images from the dataset
2. Detect and preprocess faces
3. Train PCA model
4. Extract features
5. Generate biometric keys
6. Evaluate performance
7. Display visualizations

### Streamlit Web Interface

Launch the interactive web interface:

```bash
streamlit run ui/app.py
```

The interface provides:
- **Train Model**: Load dataset and train PCA model
- **Face Recognition**: Upload and recognize faces
- **Key Generation**: Generate cryptographic keys from faces
- **Encryption/Decryption**: Encrypt/decrypt data using face-based keys
- **Performance Evaluation**: View system metrics

## Modules Overview

### 1. Preprocessing (`preprocessing/`)
- Grayscale conversion
- Image resizing
- Gaussian blur for noise reduction
- Histogram equalization for contrast enhancement
- Normalization (min-max, z-score, L2)

### 2. Segmentation (`segmentation/`)
- Face detection using Haar Cascade
- Face region extraction
- Face alignment and cropping

### 3. Feature Extraction (`feature_extraction/`)
- PCA-based dimensionality reduction
- Eigenfaces generation
- Feature vector extraction

### 4. Key Generation (`key_generation/`)
- Feature quantization (uniform/adaptive)
- Binary conversion
- Cryptographic key generation (128/256-bit)
- Key entropy calculation

### 5. Encryption (`encryption/`)
- AES encryption/decryption (AES-128, AES-192, AES-256)
- CBC mode with PKCS7 padding
- File encryption support

### 6. Evaluation (`evaluation/`)
- Euclidean, Hamming, and Cosine distance metrics
- FAR (False Acceptance Rate) calculation
- FRR (False Rejection Rate) calculation
- Accuracy and EER (Equal Error Rate)

### 7. Utils (`utils/`)
- Data loading utilities
- Visualization functions
- Dataset organization

## Example Workflow

```python
from preprocessing import Preprocessor
from segmentation import FaceDetector
from feature_extraction import PCAExtractor
from key_generation import BiometricKeyGenerator
from encryption import AESEncryptor

# Initialize components
preprocessor = Preprocessor(target_size=(100, 100))
face_detector = FaceDetector()
pca_extractor = PCAExtractor(n_components=50)
key_generator = BiometricKeyGenerator(key_length=256)

# Load and process image
image = cv2.imread("face.jpg")
face = face_detector.detect_and_extract(image)
processed = preprocessor.preprocess(face)

# Extract features (requires trained model)
features = pca_extractor.transform_single(processed)

# Generate key
key = key_generator.generate_key(features, method='uniform')

# Encrypt data
encryptor = AESEncryptor(key)
ciphertext, iv = encryptor.encrypt("Secret message")
```

## Performance Metrics

- **FAR (False Acceptance Rate)**: Rate of impostors incorrectly accepted
- **FRR (False Rejection Rate)**: Rate of genuine users incorrectly rejected
- **Accuracy**: Overall classification accuracy
- **EER (Equal Error Rate)**: Point where FAR = FRR

## Dataset Requirements

- **ORL Face Dataset**: Standard format with subjects in separate folders (s1, s2, ...)
- **Custom Dataset**: Any directory with face images (jpg, png, bmp, pgm)
- Images should contain clear frontal faces
- Recommended size: 100x100 pixels after preprocessing

## Configuration

Key parameters can be adjusted in `main.py`:
- `TARGET_SIZE`: Face image size (default: 100x100)
- `N_COMPONENTS`: Number of PCA components (default: 50)
- `TRAIN_RATIO`: Training data ratio (default: 0.7)
- `KEY_LENGTH`: Key length in bits (default: 256)

## Technical Details

### Key Generation Process

1. **Feature Extraction**: PCA features are extracted from face images
2. **Quantization**: Features are quantized to discrete values (uniform or adaptive)
3. **Binary Conversion**: Quantized features are converted to binary representation
4. **Hashing**: Binary data is hashed (SHA-256) to generate fixed-length keys
5. **Key Length**: Keys are adjusted to desired length (128 or 256 bits)

### Encryption

- Uses AES (Advanced Encryption Standard) in CBC mode
- PKCS7 padding for block alignment
- Random IV (Initialization Vector) for each encryption
- Supports AES-128, AES-192, and AES-256 based on key length

## Notes

- This implementation uses **classical image processing** (no deep learning)
- Haar Cascade requires good lighting and frontal faces
- PCA performance depends on number of components and dataset size
- Biometric keys are deterministic for the same face (with same preprocessing)
- Key generation is inspired by WiFaKey paper but simplified for classical methods

## Troubleshooting

1. **No faces detected**: Ensure images contain clear frontal faces with good lighting
2. **Import errors**: Install all dependencies from `requirements.txt`
3. **Dataset not found**: Check the `DATA_PATH` in `main.py` or use the Streamlit UI
4. **Memory errors**: Reduce `N_COMPONENTS` or dataset size

## References

- Inspired by: "WiFaKey: Generating Cryptographic Keys from Face in the Wild" (2024)
- Uses classical techniques: Haar Cascade, PCA, AES encryption

## License

This project is for educational purposes.

## Author

Created for Digital Image Processing course project.



## Error-correcting key layer (added Nov 2026)

The original pipeline hashed quantized PCA features, so two photos of the same person gave different keys.
`fuzzy/` adds a fuzzy commitment over a BCH code (via `galois`): a random key is bound to the face by public helper data and recovered from a close-enough photo.

Run `python evaluate_fuzzy.py` (results in `results_fuzzy.json`) or `python demo_fuzzy.py`.

Honest results on ORL/Olivetti (40 people x 10 photos; PCA fit on 20 people, the other 20 enrolled from 3 photos, 140 genuine and 3800 impostor attempts):

| BCH (n,k) | corrects | key bits | GAR | FAR |
|---|---|---|---|---|
| 127,64 | 10 | 64 | 2% | 0% |
| 127,36 | 15 | 36 | 6% | 0% |
| 127,22 | 23 | 22 | 26% | 0% |

Mean bit error between photos of the same person is about 25%, so plain PCA sign bits are too unstable for a strong key. The mechanism works (no impostor ever recovered a key), but at useful key sizes most genuine attempts fail.
Next step needed for real use: a stronger face embedding (CNN) in place of PCA. This is a research demo, not a security product.


## Pretrained face embedding (added Nov 2026)

The PCA result above was limited by the features, not the BCH layer. `embed_lfw.py` swaps PCA for a free pretrained
embedding (InsightFace `w600k_mbf`, a MobileFaceNet trained with ArcFace loss) and `evaluate_fuzzy_arcface.py` reruns the
same fuzzy-key test on LFW (62 people with 20+ photos, at most 60 each; 31 people for statistics, 31 enrolled from 5 photos;
936 genuine attempts, 3720 impostor attempts). Results are in `results_fuzzy_arcface.json`.

Mean bit error between photos of the same person: **31% with PCA (ORL), 16% with the pretrained embedding (LFW, 255 bits)**, 12% at 127 bits.

| BCH (n,k) | key bits | PCA / ORL GAR | Pretrained / LFW GAR | FAR |
|---|---|---|---|---|
| 255,87 | 87 | n/a | 14% | 0% |
| 255,47 | 47 | n/a | 59% | 0% |
| 255,29 | 29 | n/a | 72% | 0% |
| 255,21 | 21 | n/a | 84% | 0% |
| 127,29 | 29 | about 18% | 83% | 0% |
| 127,22 | 22 | 26% | n/a | n/a |
| 127,15 | 15 | n/a | 92% | 0% |

Caveats, stated plainly:
- The two columns use different datasets (ORL vs LFW) and different enrollment sizes, so they show direction, not a controlled comparison.
- Keys that work reliably are short (15 to 29 bits). A key with this little entropy is not secure against guessing. 87 bits works for only 14% of genuine attempts. This is a research demo, not a security product.
- LFW photos are already roughly aligned (funneled) and the embedding model may have seen some LFW identities during training, so real-world numbers would be worse.
- 0% false accepts is measured on 3720 attempts, which only bounds the rate, it is not zero.


## Accuracy push (added Nov 2026): alignment, ResNet-50, longer enrollment, soft decoding

Changes, each tested: (1) faces detected and 5-point aligned with InsightFace's detector instead of a fixed crop,
(2) the larger free pretrained ResNet-50 ArcFace model (`buffalo_l`) instead of MobileFaceNet, (3) 10 enrollment photos instead of 5,
(4) per-user reliability-based bit selection (already used before; the number of bits `n` turned out to matter a lot: fewer, more reliable bits means fewer errors),
(5) Chase-style soft-decision decoding: if plain BCH decoding fails, flip the 4 least reliable query bits in all 16 combinations and retry.
Settings were chosen on separate validation people; the table below is the TEST people only (21 people, 367 to 402 genuine and 1680 impostor attempts per row).
Enrollment photos are never used as attempts. Code: `evaluate_fuzzy_v3.py`, `run_final_v3.py`, `embed_lfw_aligned.py`; data: `lfw_emb_aligned.npz`; raw results: `results_fuzzy_v3.json`.

Step by step (genuine success rate at 0 false accepts in every row):

| Setup | 64-bit key (BCH 127,64) | 87-bit key (BCH 255,87) | genuine bit error (127 / 255 bits) |
|---|---|---|---|
| MobileFaceNet, aligned, 5 enrollment photos | 65% | 48% | 7.3% / 11.3% |
| + ResNet-50 | 89% | 76% | 4.6% / 8.8% |
| + 10 enrollment photos | 94% | 83% | 3.4% / 7.3% |
| + soft-decision decoding | **97%** | **89%** | 3.4% / 7.3% |

Longer keys with the final setup (ResNet-50, 10 photos, soft decoding):

| key bits | BCH | genuine success | false accepts |
|---|---|---|---|
| 50 | 127,50 | 97.5% | 0% |
| 64 | 127,64 | 96.7% | 0% |
| 78 | 127,78 | 91.0% | 0% |
| 87 | 255,87 | 88.6% | 0% |
| 107 | 255,107 | 77.9% | 0% |
| 131 | 255,131 | 66.2% | 0% |

For reference, before this push the best the project had was 29-bit keys at 72 to 83% (and 87-bit keys at 14%).

What did not help: ranking dimensions by between/within-person variance (hurt), using 511-bit codes (nearly all dimensions get used, error 20%), and splitting a 128-bit key into two blocks (same as one long code).

Caveats, stated plainly:
- A key of 64 to 131 bits is the key length, not the security level. The bits come from correlated face features and the helper data leaks some of them, so the real entropy is lower. Treat this as a research demo, not a security product.
- LFW is a cooperative, mostly frontal press-photo set; the model may have seen some LFW identities in training. Real-world numbers would be lower.
- 0% false accepts is measured on 1680 attempts per row, which bounds the rate but does not prove it is zero.
- 21 test people is small. Expect the numbers to move a few points with a different split.
