# Quick Start Guide

## Installation

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Running the System

### Option 1: Command Line (Full Pipeline)

```bash
python main.py
```

**Note**: Make sure you have face images in the `data/` directory. The script will:
- Look for ORL dataset in `data/orl_faces/`
- Or load images from `data/images/` or `data/`

### Option 2: Streamlit Web Interface (Recommended)

```bash
streamlit run ui/app.py
```

Then open your browser to the URL shown (usually http://localhost:8501)

The Streamlit UI provides an interactive interface for:
- Training the PCA model
- Face recognition
- Key generation
- Encryption/decryption
- Performance evaluation

## Dataset Setup

### For ORL Dataset:
```
data/
└── orl_faces/
    ├── s1/
    │   ├── 1.pgm
    │   ├── 2.pgm
    │   └── ...
    ├── s2/
    └── ...
```

### For Custom Dataset:
```
data/
└── images/
    ├── face1.jpg
    ├── face2.jpg
    └── ...
```

Or simply place images directly in `data/` folder.

## Basic Usage Example

```python
from preprocessing import Preprocessor
from segmentation import FaceDetector
from feature_extraction import PCAExtractor
from key_generation import BiometricKeyGenerator

# Initialize
preprocessor = Preprocessor(target_size=(100, 100))
face_detector = FaceDetector()
pca_extractor = PCAExtractor(n_components=50)
key_generator = BiometricKeyGenerator(key_length=256)

# Load and process image
import cv2
image = cv2.imread("face.jpg")
face = face_detector.detect_and_extract(image)
processed = preprocessor.preprocess(face)

# Train PCA (requires multiple images)
# pca_extractor.fit([img1, img2, ...])

# Extract features
# features = pca_extractor.transform_single(processed)

# Generate key
# key = key_generator.generate_key(features, method='uniform')
```

## Workflow

1. **Prepare Dataset**: Place face images in `data/` directory
2. **Train Model**: Run `python main.py` or use Streamlit UI
3. **Generate Keys**: Use trained model to extract features and generate keys
4. **Encrypt Data**: Use generated keys for AES encryption
5. **Evaluate**: Check FAR, FRR, and accuracy metrics

## Troubleshooting

1. **"No module named 'X'"**: Run `pip install -r requirements.txt`
2. **"No faces detected"**: Ensure images have clear frontal faces with good lighting
3. **"Dataset not found"**: Create `data/` folder and add images
4. **Streamlit errors**: Make sure streamlit is installed: `pip install streamlit`
5. **Memory errors**: Reduce number of PCA components or dataset size

## Key Parameters

- **Target Size**: Face image size after preprocessing (default: 100x100)
- **PCA Components**: Number of principal components (default: 50)
- **Key Length**: Cryptographic key length in bits (128 or 256)
- **Quantization Method**: 'uniform' or 'adaptive'

## Next Steps

- Read the full `README.md` for detailed documentation
- Explore the `ui/app.py` for interactive features
- Check `main.py` for the complete pipeline
- Experiment with different parameters for optimization


