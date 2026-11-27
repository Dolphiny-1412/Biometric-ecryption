# Deep Feature Hashing (DFH) for Biometric Encryption

Face images are mapped to 256-bit binary hash codes by a CNN, then protected with XOR encryption and SHA3-512 hashing. Based on the 2024 paper "BioDeepHash: Mapping Biometrics into a Stable Code".

## Current status (read this first)

- **Model results.** The trained model (`evaluation_results.json`) reaches **EER 9.35%**, **GAR 70.1% at FAR 1%** and **81.8% classification accuracy** on 62 LFW identities. The BioDeepHash paper reports EER 2.5% and GAR 96% at FAR 1%, so this is a working baseline, not a replication of the paper.
- **Older run.** `results/metrics.json` and `results/comparison_summary.md` come from an earlier, weaker training run (EER 33%). They are kept for history and do not describe the current model.
- **Model weights** (about 61 MB) are not in this repo. Train with `python run_all.py` or `colab_train.py`, or place `best.pth` in `models/`.
- **Not yet done:** error-correcting codes. Hash codes of the same person still differ by a few bits, so a cryptographic key cannot be derived from them directly without a fuzzy-commitment layer.
- `wifakey-v2/` is a separate classical (PCA/eigenfaces) experiment. Its keys do not match across different photos of the same person, and the accuracy figures in its REPORT.md are not backed by its own outputs. Treat it as an educational demo.
- `archive/` holds earlier prototypes.
- Requires OpenCV 4.x (`opencv-python<5`); OpenCV 5 removed the Haar cascade API used by `wifakey-v2`.


## 🚀 Features

- ✅ Automatic LFW dataset download and preprocessing
- ✅ Deep Feature Hashing (DFH) CNN architecture
- ✅ Binary hash code generation (256 bits)
- ✅ Biometric template encryption (XOR + SHA3-512)
- ✅ Comprehensive evaluation metrics (GAR, FAR, FRR, EER)
- ✅ ROC curve visualization
- ✅ Comparison with paper results
- ✅ Presentation-ready summary generation
- ✅ Google Colab compatible single-file training script

## 📁 Project Structure

```
biometric_encryption/
├── data/                  # Dataset storage (auto-created)
├── models/                # Trained model checkpoints
├── src/                   # Source code modules
│   ├── dataset.py         # LFW dataset loading
│   ├── preprocess.py      # Image preprocessing pipeline
│   ├── dfh_model.py       # DFH CNN architecture
│   ├── train.py           # Training script
│   ├── hash_encrypt.py    # Hash generation and encryption
│   ├── metrics.py         # Evaluation metrics (GAR, FAR, FRR, EER)
│   ├── evaluate.py        # Model evaluation
│   ├── compare_with_paper.py  # Results comparison
│   └── utils.py           # Utility functions
├── results/               # Evaluation results, plots, tables
├── presentation/          # Presentation materials
├── run_all.py            # Master pipeline script
├── colab_train.py        # Single-file Colab training script
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## 🛠️ Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd biometric_encryption
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 📖 Usage

### Option 1: Run Complete Pipeline (Local)

Run the master script to execute the entire pipeline:

```bash
python run_all.py
```

This will:
1. Download and preprocess the LFW dataset
2. Create and train the DFH model
3. Generate and encrypt biometric templates
4. Evaluate the model and compute metrics
5. Compare results with the paper
6. Generate presentation summary

### Option 2: Train on Google Colab

1. Upload `colab_train.py` to Google Colab
2. Run the script in a Colab notebook:

```python
# In Colab cell
exec(open('colab_train.py').read())
```

Or simply copy-paste the entire `colab_train.py` file into a Colab cell and run it.

The script will:
- Download the dataset
- Train the model
- Save checkpoints and training history

### Option 3: Run Individual Components

You can also run individual modules:

```python
# Load dataset
from src.dataset import load_lfw_pipeline
train_loader, test_loader, target_names = load_lfw_pipeline()

# Create and train model
from src.dfh_model import create_model
from src.train import train_model
model = create_model(num_classes=len(target_names), hash_bits=256)
history = train_model(model, train_loader, test_loader, num_epochs=30)

# Evaluate
from src.evaluate import evaluate_model
metrics = evaluate_model(model, test_loader, device)
```

## 📊 Results

After running the pipeline, results will be saved in the `results/` directory:

- `metrics.json`: All evaluation metrics
- `roc.png`: ROC curve plot
- `comparison_table.md`: Comparison with paper results
- `comparison_summary.md`: Detailed comparison analysis
- `encrypted_templates.json`: Encrypted biometric templates

The presentation summary will be in `presentation/summary.md`.

## 🧪 Image Processing Pipeline (Course Checklist)

This project implements a complete image-processing pipeline that matches a typical **digital image processing course** workflow:

- **Project Pipeline / Dataset Preprocessing**
  - Implemented in `src/dataset.py` (`download_lfw_dataset`, `preprocess_images`, `load_multi_dataset`) and `src/preprocess.py` (`preprocess_pipeline`, `FaceAligner`).

- **Image Cleaning**
  - **Noise/artifact handling**: images are converted to grayscale, resized with `cv2.INTER_AREA` (which performs smoothing) and optionally augmented with random noise/brightness and flips in `ImageAugmentation` (regularizes noisy samples).
  - The preprocessing pipeline is the right place to plug in extra denoising filters (e.g., median / Gaussian) if needed.

- **Image Restoration**
  - **Quality improvement**: face alignment and cropping via `FaceAligner` correct for acquisition variations (shift/scale of faces).
  - Contrast and intensity are normalized to `[0, 1]` (`normalize_image` and `preprocess_images`), which acts as a simple radiometric correction.

- **Image Transformation**
  - **Color space**: all inputs are converted to **grayscale** using OpenCV (`cv2.IMREAD_GRAYSCALE` and `color=False` in `fetch_lfw_people`).
  - **Geometric transforms**: resizing and face-aligned cropping (translation + scaling) are done in `FaceAligner.align_face` and `preprocess_images`.

- **Normalization**
  - All images are scaled to floating point in `[0, 1]` in `src/dataset.py:preprocess_images` and `src/preprocess.py:normalize_image`, ensuring consistent illumination/contrast before they are fed to the CNN.

- **Image Segmentation**
  - Instead of full semantic segmentation, the pipeline uses **face detection as region-of-interest segmentation**:
    - `FaceAligner.detect_face` uses a Haar cascade to locate the face bounding box.
    - The face ROI is cropped and resized in `align_face`, effectively segmenting the relevant facial region from the background.

- **Feature Extraction**
  - Hand–crafted features (Fourier, wavelets, etc.) are replaced by **learned deep features**:
    - `DFHModel` (`src/dfh_model.py`) contains 4 convolutional blocks + global average pooling that extract texture/shape information from faces.
    - The **hash layer** maps features to a compact 256‑dimensional representation that is later binarized for encryption.

- **Image Representation**
  - Each image is represented by:
    - A **continuous feature vector** (output of `hash_layer` before thresholding).
    - A **binary hash code** (0/1 vector of length 256) used for matching and encryption.
  - Histograms/ROC curves of distances and error rates are produced in `src/metrics.py` and `src/evaluate.py`.

- **Image Recognition and Classification**
  - The classifier head in `DFHModel` performs **identity classification** using cross‑entropy loss.
  - During evaluation, **verification** is performed via Hamming distance between hash codes plus biometric metrics (GAR, FAR, FRR, EER) in `src/metrics.py`.

- **Image Post‑processing**
  - For visualization, hash codes and encrypted codes are converted to images in `src/evaluate.py` (`_code_to_image_vector`, `visualize_encryption_demo`).
  - Additional smoothing/sharpening or morphological operations can be added on these images if a specific experiment requires them.

- **Image Analysis & Interpretation**
  - Pairwise distance analysis, ROC curves, and metric computation are implemented in `src/metrics.py` and `src/evaluate.py`.
  - `results/metrics.json`, `results/comparison_table.md`, and `presentation/summary.md` interpret what the numbers mean (EER, GAR, etc.) in the context of BioDeepHash.

- **Visualization and Display**
  - Static visualizations: ROC curves and encryption demo figures in `results/`.
  - **Interactive UI**: the Streamlit app in `app.py` shows:
    - Original image, hash‑code image, and encrypted‑code image.
    - Match threshold slider and basic explanations / AI‑style Q&A.

- **Validation and Evaluation**
  - Implemented in `src/metrics.py`, `src/evaluate.py`, and `run_all.py`:
    - Computes EER, GAR at specific FAR values, optimal thresholds, and ROC curves.
    - Compares against paper results in `src/compare_with_paper.py`.

- **Documentation**
  - High‑level project description in `README.md`.
  - Automatically generated **presentation summary** in `presentation/summary.md` (called from `run_all.py`).
  - Comparison tables and summaries in `results/` describe methodology and findings.

Together, these components cover the **full image‑processing pipeline + user interface** typically required in a digital image processing project.

## 🔬 Model Architecture

The DFH model consists of:

- **4 Convolutional Blocks**: Each with 2 conv layers + BatchNorm + ReLU + MaxPool
- **Global Average Pooling**: Reduces spatial dimensions
- **Fully Connected Layers**: Feature extraction
- **Hash Layer**: Maps features to continuous values via tanh
- **Binary Thresholding**: Converts to binary hash codes (0/1)

**Output**: 256-bit binary hash codes

## 🔐 Encryption Pipeline

1. **Hash Generation**: CNN extracts features → binary hash code
2. **XOR Encryption**: Hash code XORed with random secret key
3. **SHA3-512 Hashing**: Encrypted code hashed for template protection
4. **Verification**: Hamming distance comparison with stored templates

## 📈 Evaluation Metrics

- **GAR (Genuine Acceptance Rate)**: Percentage of genuine users correctly accepted
- **FAR (False Acceptance Rate)**: Percentage of impostors incorrectly accepted
- **FRR (False Rejection Rate)**: Percentage of genuine users incorrectly rejected
- **EER (Equal Error Rate)**: Point where FAR = FRR (lower is better)

## 📝 Configuration

Key parameters in `run_all.py`:

```python
config = {
    'min_faces_per_person': 20,    # Minimum faces per person in LFW
    'target_size': (128, 128),      # Image size
    'test_size': 0.2,               # Test split ratio
    'batch_size': 32,               # Training batch size
    'hash_bits': 256,               # Hash code length
    'num_epochs': 30,                # Training epochs
    'learning_rate': 1e-4,           # Learning rate
    'lambda_hash': 0.1              # Hash loss weight
}
```

## 🎓 Paper Comparison

The project compares results with the BioDeepHash 2024 paper:

| Metric | Paper Result | Our Result |
|--------|--------------|------------|
| GAR@FAR=0.01 | 96.0% | ~XX% |
| EER | 2.5% | ~XX% |

*Note: Results may vary due to different random seeds, dataset splits, or implementation details.*

## 🔧 Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU training)
- See `requirements.txt` for full list

## 📚 References

- **BioDeepHash**: Mapping Biometrics into a Stable Code (2024)
- **LFW Dataset**: http://vis-www.cs.umass.edu/lfw/

## 🤝 Contributing

Feel free to submit issues or pull requests!

## 📄 License

This project is for educational purposes. Please cite the original BioDeepHash paper if you use this code.

## 💡 Tips for Google Colab

1. **Enable GPU**: Runtime → Change runtime type → GPU
2. **Mount Google Drive** (optional, to save models):
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. **Install dependencies**:
   ```python
   !pip install torch torchvision opencv-python numpy matplotlib scikit-learn pandas tqdm pycryptodome
   ```

## 🐛 Troubleshooting

- **Out of memory**: Reduce `batch_size` or `min_faces_per_person`
- **Slow training**: Enable GPU or reduce image size
- **Import errors**: Ensure all dependencies are installed: `pip install -r requirements.txt`

---

**Happy coding! 🚀**

