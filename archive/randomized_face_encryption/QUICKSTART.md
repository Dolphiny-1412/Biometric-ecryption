# Quick Start Guide

## Installation

```bash
pip install -r requirements.txt
```

## Running the GUI

```bash
streamlit run gui/streamlit_app.py
```

Open your browser to `http://localhost:8501`

## Running from Command Line

```bash
python main.py path/to/face_image.jpg
```

## Testing Randomness

```bash
python tests/test_randomness.py
```

This verifies that each execution produces different outputs.

## Example Usage

### Python API

```python
from src.randomness import SecureRandomGenerator
from src.preprocessing import preprocess_image
from src.feature_extraction import extract_features, SimpleCNNFeatureExtractor
from src.encryption_methods import apply_randomized_encryption
from src.hash_generation import generate_hash, HashGenerator
from src.cancelable_encryption import encrypt_template
from src.face_like_generator import generate_face_like_image
from PIL import Image
import numpy as np

# Load image
image = Image.open("face.jpg")
image_array = np.array(image)

# Initialize
rng = SecureRandomGenerator()
preprocessed = preprocess_image(image_array)

# Extract features
feature_extractor = SimpleCNNFeatureExtractor(output_dim=512)
features = extract_features(preprocessed, model=feature_extractor, device='cpu')

# Encrypt
encrypted_features, encryption_log = apply_randomized_encryption(features, rng, min_methods=4)

# Generate hash
hash_generator = HashGenerator(input_dim=len(encrypted_features), hash_bits=256)
continuous_hash, binary_hash = generate_hash(encrypted_features, model=hash_generator, device='cpu')

# Encrypt template
encrypted_template, template_hash, xor_key, template_params = encrypt_template(binary_hash, rng)

# Generate face-like image
face_like_image, face_like_params = generate_face_like_image(preprocessed, rng, device='cpu')

print(f"Template Hash: {template_hash}")
```

## Output Files

After encryption, you'll get:

- `encryption_results.png` - Visualization of all outputs
- `encryption_log.json` - Complete encryption parameters

## Key Features

- ✅ Different outputs every run
- ✅ 4-5 randomized encryption methods
- ✅ Non-invertible encryption
- ✅ Cancelable templates
- ✅ Face-like visual obfuscation

