## Title  
**Deep Feature Hashing for Biometric Encryption: Implementation, Evaluation, and Practical Demonstration**

---

## 1. Introduction

Biometric systems (face, fingerprint, iris) are increasingly used for authentication. However, storing raw biometric templates (images or feature vectors) creates strong privacy and security risks: they can be stolen, copied, or misused, and unlike passwords, biometrics cannot be “reset”.

This project implements and extends a recent 2024 method, **BioDeepHash / Deep Feature Hashing (DFH)**, whose central idea is:

- Learn a **deep neural network** that maps biometric images into **stable binary hash codes**.
- Use these hash codes as the basis for a **biometric encryption** scheme:
  - Binary code → XOR with a secret key → hash with SHA3‑512 → stored template.
- Perform **verification** using **Hamming distance** over binary codes while protecting the original biometrics.

The project delivers:

- A full **training and evaluation pipeline** in PyTorch.
- A **hash-based encryption module** with XOR and SHA3‑512.
- A set of **biometric performance metrics** (EER, GAR, FAR, FRR) and ROC plots.
- A **Streamlit graphical user interface (GUI)** that demonstrates enrollment and verification with explanations.
- Auto-generated **reports and presentation material** (markdown summaries, comparison tables).

The codebase is intended both as a **research reproduction** of the 2024 BioDeepHash method and as a **teaching/demo tool** for a Digital Image Processing course and a master’s thesis project.

---

## 2. Overall System Architecture

At a high level, the system consists of the following modules:

- **Dataset & Preprocessing**  
  - `src/dataset.py`, `src/preprocess.py`
- **Model (Deep Feature Hashing CNN)**  
  - `src/dfh_model.py`
- **Training Pipeline & Hash Loss**  
  - `src/train.py`, `run_all.py`
- **Hashing & Biometric Encryption**  
  - `src/hash_encrypt.py`
- **Evaluation & Metrics**  
  - `src/metrics.py`, `src/evaluate.py`
- **Comparison with Paper Results**  
  - `src/compare_with_paper.py`
- **Presentation & Documentation Generation**  
  - `run_all.py` → `presentation/summary.md`, `results/comparison_*.md`
- **User Interface (Streamlit GUI)**  
  - `app.py`

The master script `run_all.py` orchestrates the complete pipeline:

1. Load and preprocess datasets.
2. Build and train the DFH model.
3. Evaluate performance and produce metrics/plots.
4. Generate and encrypt templates.
5. Compare with the original paper.
6. Generate presentation-ready documentation.

---

## 3. Dataset and Preprocessing

### 3.1 Datasets

The project is built primarily on **LFW (Labeled Faces in the Wild)**, a standard unconstrained face recognition dataset.

- Loader: `src/dataset.py`
  - `download_lfw_dataset(...)`
    - Uses `sklearn.datasets.fetch_lfw_people`.
    - Parameters:
      - `min_faces_per_person` (default 20) – only keep identities with sufficient samples.
      - `resize=0.5`, `color=False` – grayscale, resized half-resolution before final resizing.
  - Returns:
    - `images`: `N × H × W` grayscale images.
    - `labels`: numeric person IDs.
    - `target_names`: list of person names.

Additionally, the project supports **folder-based custom datasets**:

- `load_multi_dataset(...)` and `_collect_folder_images(...)`:
  - Expected folder structure: `root/person_name/*.jpg|*.png`
  - Each subfolder corresponds to one identity.
  - Paths and dataset names are configured in `run_all.py`.

### 3.2 Image Preprocessing Pipeline

Preprocessing is split across `src/dataset.py` and `src/preprocess.py`.

#### 3.2.1 Basic Preprocessing (`preprocess_images`)

In `src/dataset.py`:

- `preprocess_images(images, target_size=(128, 128))`:
  - **Resize** using `cv2.resize` with `INTER_AREA` (smoothing downsampling).
  - **Normalize** pixel values to `[0,1]` by dividing by 255.0.
  - Returns `float32` arrays of shape `(N, 128, 128)`.

This step ensures:

- Consistent spatial dimensions (128×128).
- Consistent radiometric scale (0–1).

#### 3.2.2 Face Alignment and Refinement (`preprocess.py`)

More advanced preprocessing is implemented in `src/preprocess.py`:

- **FaceAligner**:
  - Uses OpenCV’s **Haar cascade** (`haarcascade_frontalface_default.xml`) to detect faces.
  - `detect_face(image)`:
    - Converts to `uint8` if needed.
    - Runs `detectMultiScale`.
    - Returns the largest detected bounding box `(x, y, w, h)` or `None`.
  - `align_face(image, target_size=(128,128))`:
    - If a face is detected:
      - Adds padding around the face box.
      - Crops ROI and resizes to target size.
    - If no face is detected:
      - Fallback: resize the entire image.

- **Normalization**:
  - `normalize_image(image)`:
    - Ensures intensity in `[0,1]`.
    - If max > 1, divides by 255.0.

- **Data Augmentation** (for robustness to noise, illumination, orientation):
  - `ImageAugmentation` provides:
    - `random_flip`: horizontal flip.
    - `random_brightness`: multiplicative scaling in [1−factor, 1+factor].
    - `random_noise`: Gaussian noise addition.
  - `augment(image, ...)` composes these stochastically.

- **Full Preprocess Pipeline**:
  - `preprocess_pipeline(images, align_faces=True, target_size=(128,128), normalize=True)`:
    - For each image:
      - Convert to `uint8`.
      - Face-align and resize.
      - Normalize to `[0,1]`.

In practice, LFW loading uses the simpler `preprocess_images`, but `preprocess_pipeline` is provided for finer control or extended experiments (e.g., adding alignment or extra noisy conditions).

---

## 4. Deep Feature Hashing Model

### 4.1 Architecture Overview

Defined in `src/dfh_model.py`:

- Class: `DFHModel(nn.Module)`
  - Input: `B × 1 × 128 × 128` grayscale images.
  - Backbone: 4 **convolutional blocks** with BatchNorm and ReLU, each followed by max pooling:
    - Block 1: `1 → 64` filters, 3×3 convs, BN, ReLU, MaxPool (128 → 64).
    - Block 2: `64 → 128`, MaxPool (64 → 32).
    - Block 3: `128 → 256`, MaxPool (32 → 16).
    - Block 4: `256 → 512`, MaxPool (16 → 8).
  - **Global Average Pooling**: reduces `8×8` spatial maps to a 512-d vector.
  - Fully-connected layer: 512 → 512 with BatchNorm and Dropout.
  - **Hash layer**: 512 → `hash_bits` (default 256) with `tanh` activation (continuous hash `h_c ∈ [-1,1]^L`).
  - **Classifier**: `hash_bits → num_classes` (identity recognition head).

Outputs:

- `continuous_hash`: real-valued vector, used for classification.
- `binary_hash`: `(continuous_hash > 0).float()`, a 0/1 vector used for hashing and encryption.
- `logits`: class scores for cross-entropy loss.

### 4.2 Model Creation and Initialization

- `create_model(num_classes, hash_bits=256, input_size=(128,128))`:
  - Instantiates `DFHModel`.
  - Applies **Kaiming (He) initialization** to Conv and Linear layers.
  - Sets BatchNorm scales to 1, biases to 0.

The model therefore implements **end‑to‑end learned feature extraction and hashing**.

---

## 5. Training Procedure

Training logic is in `src/train.py`, with orchestration in `run_all.py`.

### 5.1 Loss Functions

Two losses are combined:

1. **Classification Loss**: Cross-Entropy  
   - `criterion = nn.CrossEntropyLoss()`  
   - Encourages correct identity prediction.

2. **Hash Loss (Quantization + Entropy Loss)**: `HashLoss`  
   - Defined in `src/train.py`:
     - Input: continuous hash `h_c ∈ [-1,1]^L`.
     - **Entropy / balance loss**:
       - Compute mean per bit across batch: `mean_hash = h_c.mean(dim=0)`.
       - Penalize deviation from zero: `entropy_loss = mean(mean_hash^2)`.
       - Encourages each bit to be roughly 50/50 across the dataset, maximizing entropy.
     - **Quantization loss**:
       - Encourage values close to ±1: `quantization_loss = mean((1 - |h_c|)^2)`.
       - Minimizes distance to target binary values.
     - Total hash loss:
       \[
       L_{\text{hash}} = \alpha \cdot \text{entropy\_loss} + \beta \cdot \text{quantization\_loss}
       \]
       where typically \(\alpha = \beta = 0.1\).

3. **Total Loss**:  
   - `L_total = L_cls + λ_hash * L_hash`, with `λ_hash` configurable (default 0.1).

### 5.2 Optimizer and Scheduler

- Optimizer: `Adam` with weight decay:
  - `optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)`
- Learning rate scheduler:
  - `ReduceLROnPlateau` on validation loss with `factor=0.5`, `patience=5`.

### 5.3 Training Loop

Functions:

- `train_epoch(...)`:
  - Iterates over `train_loader`.
  - Moves images/labels to device.
  - Computes `logits, continuous_hash = model(images)`.
  - Computes losses, backprop, optimizer step.
  - Tracks running losses and accuracy, updates a tqdm progress bar.

- `validate(...)`:
  - Similar loop without gradient.
  - Computes validation loss and accuracy.

- `train_model(...)`:
  - High-level training pipeline:
    - Initializes model, optimizer, losses, scheduler.
    - Supports checkpoint **resume** via `load_checkpoint`.
    - For each epoch:
      - Train → validate → update scheduler.
      - Track history: train/val loss & accuracy.
      - Save:
        - `models/latest.pth` every epoch.
        - `models/best.pth` when validation accuracy improves.
        - `models/training_history.json` (for later analysis).
    - Prints epoch metrics and best validation accuracy.

Default configuration (in `run_all.py`):

- `num_epochs = 30`
- `hash_bits = 256`
- `batch_size = 32`
- `learning_rate = 1e-4`
- `lambda_hash = 0.1`

---

## 6. Biometric Encryption Pipeline

Implemented in `src/hash_encrypt.py` and used in both evaluation and GUI.

### 6.1 Hash Code Generation

- `generate_hash_codes(model, loader, device)`:
  - For each batch:
    - Run `model(x, return_hash=True)` → `binary_hash`.
    - Collect binary hashes and corresponding labels.
  - Returns:
    - `hash_codes`: `N × hash_bits` (0/1 uint8 matrix).
    - `labels`: `N` class indices.

### 6.2 Template Encryption Scheme

Core idea:

1. **Binary Hash Vector** \(h_b \in \{0,1\}^L\).
2. **Secret Key** \(k \in \{0,1\}^L\) sampled randomly.
3. **Cipher Code** \(c = h_b \oplus k\) (bitwise XOR).
4. **Stored Template** \(T = \text{SHA3-512}(c)\).

Implementation details:

- `generate_secret_key(length)`: random 0/1 vector.
- `xor_encrypt(code, key)`: bitwise XOR.
- `sha3_hash(encrypted_code)`: returns hex string of SHA3-512 digest.
- `encrypt_template(hash_code, key=None)`:
  - Optionally generates a new key.
  - Returns:
    - `encrypted_vec` (binary XOR result),
    - `hash_string` (SHA3-512 of encrypted_vec),
    - `key`.

- `verify_template(query_hash, stored_hash_string, key, threshold=0.1)`:
  - Encrypts `query_hash` with `key`.
  - Hashes to `SHA3-512`.
  - Compares with stored hash; if equal, declares **match**.

This **two-layer protection** (random key + cryptographic hash) provides:

- Non-invertible templates.
- Resistance to stolen template attacks.
- Decoupling between biometric and stored template.

---

## 7. Evaluation Metrics and Analysis

### 7.1 Distance and Pairs

In `src/metrics.py`:

- **Hamming distance**:
  - `hamming_distance(hash1, hash2)` – fraction of differing bits.
- **Pairwise distances**:
  - `compute_distances(hash_codes, labels)`:
    - Builds all genuine and impostor pairs.
    - Returns:
      - `distances`: array of Hamming distances.
      - `is_genuine`: boolean array (True for genuine pairs).

### 7.2 Biometric Metrics

- `compute_far_frr(distances, is_genuine, threshold)`:
  - FAR: impostor pairs with distance ≤ threshold.
  - FRR: genuine pairs with distance > threshold.

- `compute_gar(frr)`:
  - GAR = 1 − FRR.

- `compute_eer(distances, is_genuine, num_thresholds=1000)`:
  - Sweeps thresholds from min to max distance.
  - Finds threshold where |FAR − FRR| is minimal.
  - Returns:
    - `EER` (equal error rate),
    - `optimal_threshold`.

- `compute_gar_at_far(...)`:
  - Finds GAR at a given target FAR (e.g., 0.01, 0.001).

- `compute_all_metrics(hash_codes, labels)`:
  - Computes:
    - `EER`,
    - `optimal_threshold`,
    - `GAR_at_optimal`, `FAR_at_optimal`, `FRR_at_optimal`,
    - `GAR_at_FAR_0.01`, `threshold_at_FAR_0.01`,
    - `GAR_at_FAR_0.001`, `threshold_at_FAR_0.001`.

These metrics are serialized to `results/metrics.json`.

### 7.3 ROC Curve and Visualization

- `plot_roc_curve(distances, is_genuine, save_path)`:
  - Sweeps thresholds.
  - Computes True Positive Rate (GAR) and False Positive Rate (FAR).
  - Saves ROC curve to `results/roc.png`.

- `visualize_encryption_demo(...)` (in `src/evaluate.py`):
  - Takes a sample from the test loader, visualizes:
    - Original face,
    - Binary hash code as an image,
    - Encrypted code as an image.
  - Saves images:
    - `demo_original_face.png`,
    - `demo_hash_code.png`,
    - `demo_encrypted_code.png`,
    - and a combined `demo_encryption_pipeline.png`.

### 7.4 Comparison with BioDeepHash Paper

In `src/compare_with_paper.py`:

- Paper’s reference results are hard-coded (e.g., EER ≈ 2.5%, GAR@FAR=0.01 ≈ 96%).
- `create_comparison_table(our_results, paper_results, save_path)`:
  - Produces a markdown table comparing:
    - GAR@FAR=0.01, EER, etc.
  - Saves to `results/comparison_table.md`.

- `generate_comparison_summary(our_results, paper_results, save_path)`:
  - Generates narrative text:
    - Differences in EER and GAR.
    - Possible reasons (data splits, hyperparameters, etc.).
  - Saves to `results/comparison_summary.md`.

`run_all.py` calls these functions after evaluation.

---

## 8. Auto-Generated Documentation & Presentation

### 8.1 Presentation Summary

Function `generate_presentation_summary(metrics, num_classes, config)` in `run_all.py`:

- Builds a long markdown document `presentation/summary.md` containing:

  - Project overview and goals.
  - Dataset details (LFW, number of people, image size, preprocessing).
  - Model description (architecture, hash length, number of parameters).
  - Training configuration (epochs, batch size, learning rate, loss functions).
  - Experimental results table (EER, GAR@FAR values, optimal threshold).
  - Explanation of metrics (GAR, FAR, FRR, EER).
  - End-to-end biometric encryption pipeline steps.
  - Comparison with paper results (table).
  - Implementation notes, future improvements, file structure, and usage.

This file is specifically designed for **slides or a written thesis section**.

### 8.2 High-Level README

The `README.md` file provides:

- High-level description and features.
- Project structure.
- Installation and usage instructions.
- Quick example of using the modules individually.
- Description of architecture, encryption pipeline, metrics, requirements.

An additional section **“Image Processing Pipeline (Course Checklist)”**:

- Maps classical Digital Image Processing steps (cleaning, restoration, transform, normalization, segmentation, feature extraction, representation, classification, post-processing, analysis, interpretation, visualization, validation, documentation, UI) to:
  - Specific modules (`dataset.py`, `preprocess.py`, `dfh_model.py`, `metrics.py`, `evaluate.py`, `app.py`, etc.).
  - Concrete algorithmic choices (Haar-based ROI segmentation, CNN feature extraction, Hamming-based verification, etc.).

---

## 9. User Interface (Streamlit GUI)

The file `app.py` implements a **modern, dark-themed Streamlit web app**.

### 9.1 Layout and Components

- Sidebar: `Settings`
  - Appearance: fixed to “Dark Mode”.
  - **Model Selection**:
    - Dropdown listing `.pth` files in `models/` (e.g., `models/best.pth`, `models/latest.pth`).
    - Allows choosing between checkpoints.
  - Device selector: `cpu` / `cuda`.
  - Similarity threshold slider (0–1) for match decisions.
  - Security toggles:
    - “Encrypt Templates” (enable/disable actual encryption).
    - “Demo Mode”.

- Main area:
  - Title: “AI-Powered Biometric Encryption”.
  - Tabs:
    1. **Verification** (Single-Image Encryption Demo).
    2. **Upload Codes** (future extension placeholder).
    3. **Model Info**.
    4. **AI Assistant** (local, rule-based explanations).

### 9.2 Model Loading

- `load_model(checkpoint_path, device_str)`:
  - Loads checkpoint via `torch.load`.
  - Infers:
    - `num_classes` from checkpoint or `classifier.weight` shape.
    - `hash_bits` from checkpoint or classifier layer shape.
  - Rebuilds `DFHModel` with matching dimensions.
  - Loads weights and moves to device.
  - Caches model with `@st.cache_resource` for efficiency.

### 9.3 Image Processing and Inference

- `preprocess_image_bytes(file_bytes)`:
  - Reads uploaded PNG/JPG as grayscale with OpenCV.
  - Returns:
    - `display_img` (256×256 image for visualization).
    - `tensor` shaped `(1,1,128,128)` normalized to [0,1] as PyTorch tensor.

- `run_inference(...)`:
  - Takes a reference image (and optionally a test image) plus a secret key.
  - Computes:
    - Binary hash for reference (and test).
    - XOR encryption and SHA3-512.
    - Hamming distance between hashes (if both images provided).
    - Visual hashes and encrypted images using `code_to_image(...)`.

The GUI displays:

- Original image.
- Binary hash as a grayscale image.
- Encrypted code as a grayscale image.
- Optionally partial SHA3-512 string for encrypted template.

### 9.4 Explanation / “AI Assistant”

Two simple, rule-based assistants:

- Local Q&A about the **current encryption result** (on Verification tab).
- General Q&A about the **pipeline** (AI Assistant tab).

Both are implemented via `answer_user_question(question)` with keyword-based responses explaining:

- Hashing.
- Encryption.
- Hamming distance and match decision.
- Pipeline steps.
- Security considerations.

Session state is used to maintain conversation history and re-render after each message.

---

## 10. Experimental Results (Example)

Training and evaluation logs (e.g. from a representative run) show typical performance:

- Training:
  - 30 epochs.
  - Final training accuracy ≈ 95%.
- Evaluation:
  - EER ≈ 33%.
  - GAR@FAR=0.01 ≈ 0%.
  - GAR@FAR=0.001 ≈ 1–2%.

These values suggest:

- The task is challenging on this configuration.
- There may be overfitting or mismatch between classification and verification protocols.

These metrics, along with ROC curves and comparison tables, are used in the thesis to:

- Analyze the **gap** between the reproduced implementation and original paper’s numbers.
- Discuss potential causes: dataset splits, training regime, network size, lack of advanced augmentations, differences in evaluation protocol.

---

## 11. Limitations and Future Work

### 11.1 Limitations

- **Performance Gap** vs. paper:
  - Higher EER and lower GAR than reported BioDeepHash results.
  - Likely due to:
    - Simpler augmentation.
    - Potential differences in dataset preprocessing or alignment.
    - Training only on LFW vs. multiple larger datasets.

- **Single-Modality**:
  - Only face images are considered; no multimodal biometrics.

- **Simple Encryption Scheme**:
  - XOR + SHA3-512 is conceptually strong but:
    - Does not integrate more advanced cryptographic primitives (e.g. fuzzy commitment, homomorphic encryption).
    - Key management and storage are treated at a conceptual level.

- **Limited Segmentation**:
  - Uses face detection as ROI segmentation rather than full semantic segmentation.

### 11.2 Future Improvements

- Replace CNN backbone with a modern architecture (ResNet, EfficientNet, Vision Transformer).
- Add advanced image augmentation (random crops, blur, color jitter, CutMix).
- Implement additional **hash learning losses**: contrastive, triplet, center loss, or binary reconstruction constraints.
- Explore **cross-dataset evaluation** (train on one dataset, test on another).
- Integrate privacy-preserving schemes (homomorphic encryption, secure multi-party computation).
- Extend GUI with:
  - Multi-image verification,
  - ROC/metric visualization panels,
  - Interactive threshold adjustment and performance feedback.

---

## 12. How to Run and Reproduce

### 12.1 Environment Setup

```bash
pip install -r requirements.txt
```

Key dependencies:

- Python 3.8+
- PyTorch 2.0+
- torchvision, numpy, matplotlib, scikit-learn
- OpenCV (`opencv-python`)
- PyCryptodome (for SHA3-512)
- Streamlit

### 12.2 Full Pipeline (Training + Evaluation + Docs)

```bash
python run_all.py
```

This will:

1. Download + preprocess LFW.
2. Train DFH model.
3. Evaluate and compute all metrics.
4. Generate hash codes and encrypted templates.
5. Compare with paper results.
6. Generate:
   - `results/metrics.json`
   - `results/roc.png`
   - `results/comparison_table.md`
   - `results/comparison_summary.md`
   - `presentation/summary.md`

### 12.3 Launching the GUI

On Windows, double-click `run_app.bat` or from terminal:

```bash
streamlit run app.py
```

Then open the browser at `http://localhost:8501`.

---

## 13. Conclusion

This project implements a **complete, research-grade pipeline** for **Deep Feature Hashing-based biometric encryption**, closely aligned with the 2024 BioDeepHash paper. It covers:

- End‑to‑end **image processing** for face biometrics (preprocessing, feature extraction, hashing, encryption).
- **Model training and evaluation** with state-of-the-art biometric metrics.
- A practical **user interface** illustrating the transformation from face image to encrypted template.
- Automatically generated **documentation and presentation materials** suitable for a **master’s thesis** and classroom demonstrations.

As a master’s research project, it demonstrates:

- The feasibility of mapping classical digital image processing concepts onto modern deep-learning pipelines.
- The challenges of reproducing cutting-edge research results in practice.
- A solid foundation for further experimentation, optimization, and extension into more advanced biometric security schemes.


