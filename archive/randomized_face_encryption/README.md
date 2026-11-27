# Randomized Multi-Layer Face Encryption System

**Cancelable Biometrics with Face-Like Visual Obfuscation**

A comprehensive system for encrypting facial biometric data using multiple randomized encryption methods, ensuring different outputs on every execution.

## Features

- ✅ **True Randomness:** Different outputs on every execution
- ✅ **Multi-Layer Encryption:** 5 randomized encryption methods (at least 4 applied per run)
- ✅ **Non-Invertible:** Original face cannot be reconstructed
- ✅ **Cancelable Templates:** Templates can be revoked and regenerated
- ✅ **Face-Like Obfuscation:** Generates face-like encrypted images
- ✅ **Dynamic Logging:** Real-time encryption parameter display
- ✅ **GUI Support:** Streamlit-based web interface

## Installation

```bash
# Clone repository
git clone <repository-url>
cd randomized_face_encryption

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Command-Line Interface

```bash
python main.py path/to/face_image.jpg --output-dir output --device cpu --hash-bits 256
```

**Arguments:**
- `image_path`: Path to input face image
- `--output-dir`: Directory to save outputs (default: "output")
- `--device`: Device to use ("cpu" or "cuda")
- `--hash-bits`: Number of hash bits (default: 256)
- `--min-methods`: Minimum encryption methods to apply (default: 4)

### Streamlit GUI

```bash
streamlit run gui/streamlit_app.py
```

Then open your browser to `http://localhost:8501`

## System Architecture

1. **Image Preprocessing:** Convert to grayscale, resize to 128×128
2. **CNN Feature Extraction:** Extract 512-dimensional feature vector
3. **Randomized Encryption:** Apply 4-5 randomly selected encryption methods
4. **Hash Generation:** Generate continuous and binary hash codes
5. **Template Encryption:** XOR encryption + SHA-512 hashing
6. **Face-Like Generation:** Random encoder-decoder with distortions

## Encryption Methods

- **Method A:** Random Orthogonal Projection
- **Method B:** Feature Index Shuffling
- **Method C:** Frequency-Domain Masking
- **Method D:** Non-Linear Chaos Mapping
- **Method E:** Feature Mixing (Cross-Identity Style)

## Outputs

- **Original Image:** Preprocessed input image
- **Binary Hash Image:** 16×16 visualization of binary hash
- **Encrypted Template:** 16×16 visualization of encrypted template
- **Face-Like Image:** 128×128 face-like encrypted image
- **Encryption Log:** JSON file with all parameters

## Security Guarantees

- **Non-Invertibility:** Original biometric data cannot be recovered
- **Cancelability:** Templates can be revoked and regenerated
- **Template Revocability:** Multiple independent templates per identity
- **Resistance to Reconstruction:** No biometric leakage in outputs
- **Visualization ≠ Biometric Data:** Encrypted images contain no recoverable identity

## Testing

```bash
# Test randomness (verify different outputs)
python tests/test_randomness.py

# Test non-invertibility
python tests/test_security.py
```

## Documentation

See `docs/Randomized_Multi_Layer_Face_Encryption_Technical_Document.md` for complete technical documentation.

## License

[Your License Here]

## Citation

If you use this system in your research, please cite:

```
Randomized Multi-Layer Face Encryption with Cancelable Biometrics and Face-Like Visual Obfuscation
Biometric Security Research Team, 2024
```

