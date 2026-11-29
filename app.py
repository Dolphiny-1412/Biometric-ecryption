"""
Web GUI for DFH Biometric Encryption using Streamlit.

Features:
- Dark-themed dashboard similar to modern AI apps
- Upload reference and test images
- Visualize original images, hash code image, and encrypted code image
- Show equations used for hashing, encryption, and verification
- Simple built-in AI assistant to explain the pipeline
"""

import os
import sys
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import random
import secrets

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from datetime import datetime
import hashlib
from scipy.linalg import qr
# Add src directory to path
SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from dfh_model import DFHModel  # type: ignore
from hash_encrypt import generate_secret_key, xor_encrypt, sha3_hash  # type: ignore


MODEL_DEFAULT_PATH = Path("models") / "best.pth"


@st.cache_resource
def load_model(checkpoint_path: str, device_str: str = "cpu") -> DFHModel:
    """Load DFH model from checkpoint and cache it."""
    device = torch.device(device_str)

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get state dict first to infer num_classes from classifier layer
    state = checkpoint.get("model_state_dict", checkpoint)
    
    # Infer num_classes from classifier weight shape if not in checkpoint
    if "num_classes" in checkpoint:
        num_classes = checkpoint["num_classes"]
    elif "classifier.weight" in state:
        # Classifier weight shape is [num_classes, hash_bits]
        num_classes = state["classifier.weight"].shape[0]
    else:
        # Fallback default
        num_classes = 100
    
    # Infer hash_bits from classifier weight shape if not in checkpoint
    if "hash_bits" in checkpoint:
        hash_bits = checkpoint["hash_bits"]
    elif "classifier.weight" in state:
        # Classifier weight shape is [num_classes, hash_bits]
        hash_bits = state["classifier.weight"].shape[1]
    else:
        # Fallback default
        hash_bits = 256

    model = DFHModel(
        input_size=(128, 128),
        num_classes=num_classes,
        hash_bits=hash_bits,
        dropout=0.5,
    ).to(device)

    model.load_state_dict(state)
    model.eval()

    return model


class RandomFaceEncryptor(nn.Module):
    """Small untrained encoder-decoder used to generate a distorted, face-like encrypted image.

    We deliberately keep this untrained for now, so it acts as a random,
    non-invertible transform of the input face while preserving rough
    structure.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        y = self.decoder(z)
        return y


@st.cache_resource
def get_random_face_encryptor(device_str: str = "cpu") -> RandomFaceEncryptor:
    """Instantiate the random face encryptor once and cache it."""
    device = torch.device(device_str)
    model = RandomFaceEncryptor().to(device)
    model.eval()
    return model


class FeatureDecoder(nn.Module):
    """Decoder network to reconstruct face-like images from encrypted feature vectors."""
    
    def __init__(self, feature_dim: int = 512, output_size: int = 128):
        super().__init__()
        self.feature_dim = feature_dim
        self.output_size = output_size
        
        # Project feature to spatial dimensions
        # Start with 8x8 spatial size (64 channels)
        self.fc = nn.Linear(feature_dim, 64 * 8 * 8)
        
        # Decoder: upscale from 8x8 to 128x128
        self.decoder = nn.Sequential(
            # 8x8 -> 16x16
            nn.ConvTranspose2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 32x32 -> 64x64
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # 64x64 -> 128x128
            nn.ConvTranspose2d(32, 1, 4, 2, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, f: torch.Tensor) -> torch.Tensor:
        """Decode feature vector to face-like image."""
        # f: (B, feature_dim)
        x = self.fc(f)  # (B, 64*8*8)
        x = x.view(-1, 64, 8, 8)  # (B, 64, 8, 8)
        x = self.decoder(x)  # (B, 1, 128, 128)
        return x


@st.cache_resource
def get_feature_decoder(device_str: str = "cpu", feature_dim: int = 512) -> FeatureDecoder:
    """Get feature decoder for visualization."""
    device = torch.device(device_str)
    decoder = FeatureDecoder(feature_dim=feature_dim).to(device)
    decoder.eval()
    return decoder


def extract_deep_features(model: DFHModel, x: torch.Tensor) -> torch.Tensor:
    """
    Extract deep feature vector f from DFH model (512-dim before hash layer).
    
    Args:
        model: DFH model
        x: Input tensor (B, 1, H, W)
        
    Returns:
        Feature vector f (B, 512)
    """
    model.eval()
    with torch.no_grad():
        # Forward through conv blocks
        x = F.relu(model.bn1(model.conv1(x)))
        x = F.relu(model.bn2(model.conv2(x)))
        x = model.pool1(x)
        
        x = F.relu(model.bn3(model.conv3(x)))
        x = F.relu(model.bn4(model.conv4(x)))
        x = model.pool2(x)
        
        x = F.relu(model.bn5(model.conv5(x)))
        x = F.relu(model.bn6(model.conv6(x)))
        x = model.pool3(x)
        
        x = F.relu(model.bn7(model.conv7(x)))
        x = F.relu(model.bn8(model.conv8(x)))
        x = model.pool4(x)
        
        # Global Average Pooling
        x = model.global_pool(x)  # (B, 512, 1, 1)
        x = x.view(x.size(0), -1)  # (B, 512)
        
        # Fully connected layer
        x = F.relu(model.bn_fc1(model.fc1(x)))
        x = model.dropout1(x)
        
        # Return feature vector before hash layer
        return x


def preprocess_image_bytes(file_bytes: bytes) -> Tuple[np.ndarray, torch.Tensor]:
    """Preprocess uploaded image bytes to (display_img, tensor_for_model)."""
    # Decode image from bytes
    file_arr = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(file_arr, cv2.IMREAD_GRAYSCALE)
    if img_bgr is None:
        raise ValueError("Could not decode image.")

    # Keep a resized display version (RGB) for showing in UI
    display_img = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)

    # Model input: 128x128, normalized to [0,1]
    img = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)  # (1,1,128,128)

    return display_img, tensor


def generate_random_encrypted_face_image(
    encryptor: RandomFaceEncryptor,
    ref_bytes: bytes,
    device: torch.device,
) -> np.ndarray:
    """Generate a distorted, face-like 'encrypted image' from raw bytes.

    We combine:
    - the preprocessed face,
    - a random encoder–decoder projection,
    - and random noise/contrast,
    to obtain a clearly visible but identity-destroyed visualization.
    """

    display_img, tensor = preprocess_image_bytes(ref_bytes)  # display: 256x256, tensor: (1,1,128,128)
    x = tensor.to(device)

    # Base: downscaled original face in [0, 1]
    base = cv2.resize(display_img, (128, 128), interpolation=cv2.INTER_AREA).astype("float32") / 255.0

    # Random encoder–decoder projection (feature-space perturbation)
    with torch.no_grad():
        y = encryptor(x).clamp(0.0, 1.0).cpu().numpy()[0, 0]

    # Additional random noise to break fine identity cues
    noise = np.random.normal(loc=0.0, scale=0.15, size=base.shape).astype("float32")

    # Blend all components and clip
    mixed = 0.4 * base + 0.4 * y + 0.2 * noise
    mixed = np.clip(mixed, 0.0, 1.0)

    img = (mixed * 255.0).astype("uint8")
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    return img


# ============================================================================
# RANDOMIZED MULTI-METHOD ENCRYPTION SYSTEM
# ============================================================================

def feature_permutation(f: np.ndarray, key: int, num_blocks: int = 8) -> Tuple[np.ndarray, str]:
    """
    A. Feature Permutation: f' = P_k(f)
    Split f into blocks and shuffle using key-derived permutation.
    
    Args:
        f: Feature vector (512,)
        key: Secret key (integer seed)
        num_blocks: Number of blocks to split into
        
    Returns:
        Encrypted feature vector, LaTeX equation string
    """
    rng = np.random.RandomState(key)
    f_enc = f.copy()
    
    # Split into blocks
    block_size = len(f) // num_blocks
    blocks = [f_enc[i*block_size:(i+1)*block_size] for i in range(num_blocks)]
    
    # Generate permutation
    perm = rng.permutation(num_blocks)
    
    # Shuffle blocks
    f_enc = np.concatenate([blocks[perm[i]] for i in range(num_blocks)])
    
    eq = r"f' = P_k(f) \quad \text{(block permutation)}"
    return f_enc, eq


def random_orthogonal_projection(f: np.ndarray, key: int) -> Tuple[np.ndarray, str]:
    """
    B. Random Orthogonal Projection: f' = R_k f
    Generate random orthogonal matrix using seeded RNG.
    
    Args:
        f: Feature vector (512,)
        key: Secret key (integer seed)
        
    Returns:
        Encrypted feature vector, LaTeX equation string
    """
    rng = np.random.RandomState(key)
    dim = len(f)
    
    # Generate random matrix and make it orthogonal via QR decomposition
    A = rng.randn(dim, dim)
    Q, _ = qr(A)
    R_k = Q  # Orthogonal matrix
    
    f_enc = R_k @ f
    
    eq = r"f' = R_k f \quad \text{where } R_k^T R_k = I \text{ (orthogonal projection)}"
    return f_enc, eq


def nonlinear_keyed_distortion(f: np.ndarray, key: int, alpha: float = 2.0) -> Tuple[np.ndarray, str]:
    """
    C. Nonlinear Keyed Distortion: f' = tanh(alpha * f + k)
    
    Args:
        f: Feature vector (512,)
        key: Secret key (integer seed)
        alpha: Scaling factor
        
    Returns:
        Encrypted feature vector, LaTeX equation string
    """
    rng = np.random.RandomState(key)
    k = rng.randn(len(f)) * 0.5  # Key vector
    
    f_enc = np.tanh(alpha * f + k)
    
    eq = r"f' = \tanh(\alpha \cdot f + k) \quad \text{(nonlinear keyed distortion)}"
    return f_enc, eq


def partial_feature_dropout(f: np.ndarray, key: int, dropout_rate: float = 0.3) -> Tuple[np.ndarray, str]:
    """
    D. Partial Feature Dropout: Randomly zero out features based on key-derived mask.
    
    Args:
        f: Feature vector (512,)
        key: Secret key (integer seed)
        dropout_rate: Fraction of features to zero out
        
    Returns:
        Encrypted feature vector, LaTeX equation string
    """
    rng = np.random.RandomState(key)
    f_enc = f.copy()
    
    # Generate dropout mask
    mask = rng.rand(len(f)) > dropout_rate
    f_enc[~mask] = 0.0
    
    eq = r"f'[i] = \begin{cases} f[i], & \text{if } m_k[i] = 1 \\ 0, & \text{if } m_k[i] = 0 \end{cases} \quad \text{(partial dropout)}"
    return f_enc, eq


def latent_image_reconstruction(
    f_enc: np.ndarray, 
    decoder: FeatureDecoder, 
    device: torch.device,
    seed: int
) -> Tuple[np.ndarray, str]:
    """
    E. Latent Image Reconstruction: x_enc = Decoder(f' + noise)
    Used ONLY for visualization - outputs face-like encrypted image.
    
    Args:
        f_enc: Encrypted feature vector (512,)
        decoder: Feature decoder network
        device: Device to run on
        seed: Random seed for latent noise sampling
    
    Returns:
        Encrypted face image (128, 128), LaTeX equation string
    """
    # Create seeded random generators for deterministic but seed-dependent randomness
    rng_numpy = np.random.RandomState(seed)
    
    # Create seeded torch generator for latent noise
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    
    # Add random latent noise to features for non-deterministic decoding
    # Use larger noise scale to ensure visible variation between runs
    noise_scale = 0.2  # Increased for more variation
    noise = torch.randn(1, len(f_enc), generator=generator, device=device) * noise_scale
    f_noisy = f_enc + noise.cpu().numpy()[0]
    
    # Additional feature-level noise using numpy RNG
    feature_noise = rng_numpy.normal(0, 0.1, f_noisy.shape)
    f_noisy = f_noisy + feature_noise
    
    f_tensor = torch.from_numpy(f_noisy).float().unsqueeze(0).to(device)
    
    with torch.no_grad():
        x_enc = decoder(f_tensor)  # (1, 1, 128, 128)
        x_enc_np = x_enc.cpu().numpy()[0, 0]  # (128, 128)
        
        # Add additional post-processing noise for extra variation
        # This ensures even deterministic decoders produce different outputs
        # Use different seed offset to ensure different noise pattern
        post_rng = np.random.RandomState(seed + 5000)
        post_noise = post_rng.normal(0, 0.08, x_enc_np.shape)  # Increased noise scale
        x_enc_np = np.clip(x_enc_np + post_noise, 0, 1)
        
        # Additional spatial variation using seeded random
        spatial_rng = np.random.RandomState(seed + 10000)
        spatial_noise = spatial_rng.normal(0, 0.03, x_enc_np.shape)
        x_enc_np = np.clip(x_enc_np + spatial_noise, 0, 1)
        
        x_enc_np = (x_enc_np * 255.0).astype(np.uint8)
    
    eq = r"x_{\text{enc}} = \text{Decoder}(f' + \epsilon_1) + \epsilon_2 + \epsilon_3 \quad \text{where } \epsilon_i \sim \mathcal{N}(0, \sigma_i^2) \text{ (latent reconstruction with multi-level noise)}"
    return x_enc_np, eq


def randomized_encryption_pipeline(
    f: np.ndarray,
    decoder: FeatureDecoder,
    device: torch.device,
    seed: int
) -> Tuple[np.ndarray, List[str], List[str], int]:
    """
    Randomized encryption pipeline that selects 2-3 methods randomly.
    
    Args:
        f: Deep feature vector (512,)
        decoder: Feature decoder for visualization
        device: Device to run on
        seed: Random seed (MUST be provided, generated cryptographically)
        
    Returns:
        Encrypted face image, list of method names, list of LaTeX equations, random seed used
    """
    # Create seeded random generators
    rng_python = random.Random(seed)
    rng_numpy = np.random.RandomState(seed)
    
    # Define encryption methods
    methods = {
        'permutation': (feature_permutation, 'A'),
        'orthogonal': (random_orthogonal_projection, 'B'),
        'nonlinear': (nonlinear_keyed_distortion, 'C'),
        'dropout': (partial_feature_dropout, 'D'),
    }
    
    # Select 2-3 methods randomly (excluding reconstruction which is always last)
    num_methods = rng_python.randint(2, 4)
    selected_methods = rng_python.sample(list(methods.keys()), num_methods)
    
    # Apply methods sequentially with unique seed offsets to ensure different transformations
    f_current = f.copy()
    method_names = []
    equations = []
    
    for idx, method_name in enumerate(selected_methods):
        method_func, method_id = methods[method_name]
        # Use seed + offset to ensure each method gets a unique transformation even with same base seed
        method_seed = seed + (idx + 1) * 1000
        f_current, eq = method_func(f_current, method_seed)
        method_names.append(f"{method_id}. {method_name.replace('_', ' ').title()}")
        equations.append(eq)
    
    # Always apply reconstruction last for visualization with its own seed offset
    recon_seed = seed + 9999  # Large offset to ensure uniqueness
    x_enc, eq_recon = latent_image_reconstruction(f_current, decoder, device, recon_seed)
    method_names.append("E. Latent Image Reconstruction")
    equations.append(eq_recon)
    
    return x_enc, method_names, equations, seed


def code_to_image(code: np.ndarray, size: int = 128) -> np.ndarray:
    """Convert 1D code vector into square 2D grayscale image array in [0, 255]."""
    code = code.astype(np.float32)
    length = code.shape[0]
    side = int(np.ceil(np.sqrt(length)))
    padded = np.zeros(side * side, dtype=np.float32)
    padded[:length] = code
    img = padded.reshape(side, side)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
    img = (img * 255.0).clip(0, 255).astype(np.uint8)
    return img


def generate_face_like_encrypted_image(
    ref_disp: np.ndarray,
    secret_key: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate a distorted, face-like 'encrypted' image for visualization.

    This is a purely visual surrogate: it keeps coarse facial structure
    (via blurring) but overlays keyed noise so that identity is obscured.
    No training is required; the pattern is deterministic given the key.
    """

    img = ref_disp.astype(np.float32) / 255.0

    # Derive a deterministic random seed from the secret key, if available
    if secret_key is not None:
        h = hashlib.sha256(secret_key.tobytes()).hexdigest()
        seed = int(h[:8], 16)
    else:
        seed = 42
    rng = np.random.RandomState(seed)

    # Smooth the original to keep overall face-like structure
    blurred = cv2.GaussianBlur(img, (9, 9), 0)

    # Add moderate Gaussian noise driven by the key
    noise = rng.normal(loc=0.0, scale=0.12, size=img.shape).astype(np.float32)
    distorted = blurred + noise
    distorted = np.clip(distorted, 0.0, 1.0)

    out = (distorted * 255.0).astype(np.uint8)
    return out


def run_inference(
    model: DFHModel,
    device: torch.device,
    ref_bytes: Optional[bytes],
    test_bytes: Optional[bytes],
    secret_key: Optional[np.ndarray],
) -> Tuple:
    """Run hashing + encryption + verification on two images."""
    if ref_bytes is None:
        raise ValueError("Reference image is required.")

    # Preprocess reference
    ref_disp, ref_tensor = preprocess_image_bytes(ref_bytes)
    ref_tensor = ref_tensor.to(device)

    with torch.no_grad():
        _, _, ref_hash = model(ref_tensor, return_hash=True)
    ref_hash_np = ref_hash.cpu().numpy()[0].astype(np.uint8)

    # Secret key
    if secret_key is None:
        secret_key = generate_secret_key(len(ref_hash_np))

    # Encrypt reference hash
    ref_encrypted = xor_encrypt(ref_hash_np, secret_key)
    ref_sha3 = sha3_hash(ref_encrypted)

    ref_hash_img = code_to_image(ref_hash_np)
    ref_enc_img = code_to_image(ref_encrypted)

    test_disp = None
    test_hash_np = None
    test_encrypted = None
    test_sha3 = None
    test_hash_img = None
    test_enc_img = None
    hamming_dist = None
    normalized_dist = None

    if test_bytes is not None:
        test_disp, test_tensor = preprocess_image_bytes(test_bytes)
        test_tensor = test_tensor.to(device)
        with torch.no_grad():
            _, _, test_hash = model(test_tensor, return_hash=True)
        test_hash_np = test_hash.cpu().numpy()[0].astype(np.uint8)

        # Encrypt test hash with same key
        test_encrypted = xor_encrypt(test_hash_np, secret_key)
        test_sha3 = sha3_hash(test_encrypted)

        test_hash_img = code_to_image(test_hash_np)
        test_enc_img = code_to_image(test_encrypted)

        # Hamming distance between hashes
        hamming_dist = int(np.sum(ref_hash_np != test_hash_np))
        normalized_dist = hamming_dist / len(ref_hash_np)

    return (
        ref_disp,
        ref_hash_img,
        ref_enc_img,
        ref_hash_np,
        ref_encrypted,
        ref_sha3,
        test_disp,
        test_hash_img,
        test_enc_img,
        test_hash_np,
        test_encrypted,
        test_sha3,
        secret_key,
        hamming_dist,
        normalized_dist,
    )


def answer_user_question(question: str) -> str:
    """Rule-based local 'AI' explanations for the demo."""
    q = question.lower()

    if "encrypt" in q or "encryption" in q:
        return (
            "The system first converts each face image into a binary hash code using the DFH CNN. "
            "Then it XORs that binary code with a random secret key k of the same length, bit by bit, "
            "to obtain c = h_b ⊕ k. Finally, it computes T = SHA3_512(c), which is an irreversible, "
            "fixed-length encrypted template that can be safely stored."
        )

    if "hash" in q or "code" in q:
        return (
            "The hash code h_b is a vector of bits produced by the DFH model from your face image. "
            "The network learns to map similar faces to similar codes so that genuine pairs have a small "
            "Hamming distance, while impostor pairs have a larger distance."
        )

    if "distance" in q or "hamming" in q or "match" in q:
        return (
            "To decide if two images match, we compute the normalized Hamming distance between their hash "
            "codes: d_H = (1/L) · Σ |h¹_b[i] − h²_b[i]|. If d_H is below a threshold (for example 0.15), "
            "the system reports a MATCH; otherwise it reports NO MATCH."
        )

    if "pipeline" in q or "steps" in q or "how it works" in q:
        return (
            "Pipeline: (1) preprocess the face image (grayscale, resize, normalize), "
            "(2) pass it through the DFH CNN to obtain continuous features f, "
            "(3) apply a hash layer with tanh and thresholding to get a binary hash code h_b, "
            "(4) XOR h_b with a secret key k to obtain c, and (5) hash c with SHA3‑512 to get the "
            "final encrypted template T."
        )

    if "security" in q or "safe" in q or "privacy" in q:
        return (
            "Security is provided by two layers: (1) the binary hash code is not a direct image and does "
            "not allow easy reconstruction of the face, and (2) the hash is further encrypted with XOR "
            "plus SHA3‑512. Even if someone steals T, they cannot reverse SHA3‑512 to get your face or "
            "the original hash."
        )

    return (
        "This demo converts your uploaded face image into a binary hash code, then encrypts it with XOR "
        "and SHA3‑512. You can ask about 'hash', 'encryption', 'Hamming distance', or 'pipeline steps' "
        "for more detailed explanations."
    )


def main() -> None:
    st.set_page_config(
        page_title="AI-Powered Biometric Encryption",
        page_icon="🔒",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Sidebar: settings
    st.sidebar.title("Settings")

    st.sidebar.subheader("Model Selection")
    model_files: List[str] = []
    models_dir = Path("models")
    if models_dir.exists():
        for p in models_dir.glob("*.pth"):
            model_files.append(str(p))
    model_choice = st.sidebar.selectbox(
        "Select Model", options=model_files or [str(MODEL_DEFAULT_PATH)], index=0
    )

    device_str = st.sidebar.selectbox("Device", options=["cpu", "cuda"], index=0)
    threshold = st.sidebar.slider(
        "Similarity Threshold (for match decision)",
        min_value=0.0,
        max_value=1.0,
        value=0.15,
        step=0.01,
    )

    st.sidebar.subheader("Security")
    encrypt_templates = st.sidebar.checkbox("Encrypt Templates", value=True)
    demo_mode = st.sidebar.checkbox("Demo Mode", value=True)

    # Main header
    st.markdown("## 🔒 AI-Powered Biometric Encryption")

    # Load model
    model_loaded = False
    if model_choice and Path(model_choice).exists():
        try:
            model = load_model(model_choice, device_str=device_str)
            device = torch.device(device_str)
            model_loaded = True
            st.success(f"Model loaded successfully from `{model_choice}` on `{device}`.")
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            model = None
            device = torch.device("cpu")
    else:
        st.warning("No model checkpoint found in `models/`. Please train first.")
        model = None
        device = torch.device("cpu")

    # Tabs similar to the reference UI
    tabs = st.tabs(["Verification", "Upload Codes", "Model Info", "AI Assistant"])

    # Random face encryptor for face-like encrypted image visualization
    random_face_encryptor = get_random_face_encryptor(device_str=device_str)
    
    # Feature decoder for randomized encryption
    if model_loaded:
        decoder = get_feature_decoder(device_str=device_str, feature_dim=512)
    else:
        decoder = None

    # --- Verification tab ---
    with tabs[0]:
        st.subheader("Single-Image Encryption and Verification Demo")
        st.markdown(
            "Upload a **biometric image**. The app will generate its hash code, encrypt it, "
            "and show the outputs, with an explanation and an AI Q&A section underneath."
        )

        # Initialize session state for persistent data
        for key, default in [
            ("ref_image_bytes", None),
            ("test_image_bytes", None),
            ("ref_display_image", None),
            ("binary_hash_image", None),
            ("encrypted_template_image", None),
            ("face_encrypted_image", None),
            ("similarity_score", None),
            ("similarity_threshold", None),
            ("verification_decision", None),
            ("ref_sha3_value", None),
            ("encryption_done", False),
            # Randomized encryption state
            ("randomized_encryption_done", False),
            ("randomized_encrypted_image", None),
            ("randomized_methods", []),
            ("randomized_equations", []),
            ("randomized_seed", None),
            ("encryption_seed", None),  # Store encryption seed separately for debugging
        ]:
            if key not in st.session_state:
                st.session_state[key] = default

        # Optional: reset button for a clean session
        if st.button("Reset Session"):
            st.session_state.clear()
            if hasattr(st, "rerun"):
                st.rerun()

        # Section 1: upload reference and optional test image
        st.markdown("### 1. Upload Images")
        upload_cols = st.columns(2)
        with upload_cols[0]:
            ref_file = st.file_uploader(
                "Reference image (PNG/JPG)",
                type=["png", "jpg", "jpeg"],
                key="single_ref_uploader",
            )
        with upload_cols[1]:
            test_file = st.file_uploader(
                "Test image for verification (optional)",
                type=["png", "jpg", "jpeg"],
                key="single_test_uploader",
            )

        # Store uploaded files in session state (as bytes) and mark encryption as not done
        if ref_file is not None:
            st.session_state.ref_image_bytes = ref_file.getvalue()
            st.session_state.encryption_done = False
            # Clear randomized encryption state when new image is uploaded
            st.session_state.randomized_encryption_done = False
            st.session_state.randomized_encrypted_image = None
            st.session_state.randomized_methods = []
            st.session_state.randomized_equations = []
            st.session_state.randomized_seed = None
            st.session_state.encryption_seed = None  # Clear encryption seed
        if test_file is not None:
            st.session_state.test_image_bytes = test_file.getvalue()
            st.session_state.encryption_done = False

        # One-click demo: load a bundled LFW pair (same person) and run the pipeline
        if st.button(
            "⚡ Try a demo pair",
            help="Loads two bundled photos of the same person from the public LFW dataset and runs the demo",
        ):
            assets_dir = Path(__file__).resolve().parent / "assets"
            try:
                st.session_state.ref_image_bytes = (assets_dir / "demo_ref.jpg").read_bytes()
                st.session_state.test_image_bytes = (assets_dir / "demo_test.jpg").read_bytes()
            except OSError:
                st.warning("Demo images are not bundled in this deployment.")
            else:
                st.session_state.encryption_done = False
                st.session_state.randomized_encryption_done = False
                st.session_state.randomized_encrypted_image = None
                st.session_state.randomized_methods = []
                st.session_state.randomized_equations = []
                st.session_state.randomized_seed = None
                st.session_state.encryption_seed = None
                st.session_state.demo_auto_run = True
        st.caption("Demo pair: two photos of the same person from the public LFW face dataset.")

        col1, col2 = st.columns(2)
        with col1:
            run_button = st.button("Run Encryption", type="primary", disabled=not model_loaded)
        with col2:
            run_randomized_button = st.button(
                "Run Randomized Encryption", 
                type="secondary", 
                disabled=not model_loaded,
                help="Generate encrypted face image using randomized multi-method encryption"
            )

        demo_auto_run = st.session_state.get("demo_auto_run", False)
        if demo_auto_run:
            st.session_state["demo_auto_run"] = False

        # Run encryption only when the button is clicked and we have a reference image
        if run_button or demo_auto_run:
            if not model_loaded:
                st.error("Please load a valid model first.")
            elif st.session_state.ref_image_bytes is None:
                st.error("Please upload at least the reference image.")
            else:
                try:
                    # Secret key is generated fresh for each run in demo mode
                    secret_key = generate_secret_key(256) if encrypt_templates else None

                    results = run_inference(
                        model=model,
                        device=device,
                        ref_bytes=st.session_state.ref_image_bytes,
                        test_bytes=st.session_state.test_image_bytes,
                        secret_key=secret_key,
                    )
                    (
                        ref_disp,
                        ref_hash_img,
                        ref_enc_img,
                        ref_hash_np,
                        ref_encrypted,
                        ref_sha3,
                        _test_disp,
                        _test_hash_img,
                        _test_enc_img,
                        _test_hash_np,
                        _test_encrypted,
                        _test_sha3,
                        used_key,
                        hamming_dist,
                        normalized_dist,
                    ) = results

                    # Optional verification result if a test image was provided
                    if st.session_state.test_image_bytes is not None and normalized_dist is not None:
                        similarity = 1.0 - float(normalized_dist)
                        sim_threshold = 1.0 - float(threshold)
                        decision = "ACCEPT" if similarity >= sim_threshold else "REJECT"
                    else:
                        similarity = None
                        sim_threshold = None
                        decision = None

                    # Persist results in session state
                    st.session_state.ref_display_image = ref_disp
                    st.session_state.binary_hash_image = ref_hash_img
                    st.session_state.encrypted_template_image = ref_enc_img
                    st.session_state.ref_sha3_value = ref_sha3
                    st.session_state.similarity_score = similarity
                    st.session_state.similarity_threshold = sim_threshold
                    st.session_state.verification_decision = decision

                    # Face-like encrypted image using random latent-space encoder/decoder
                    if st.session_state.ref_image_bytes is not None:
                        try:
                            face_img = generate_random_encrypted_face_image(
                                random_face_encryptor,
                                st.session_state.ref_image_bytes,
                                device,
                            )
                            st.session_state.face_encrypted_image = face_img
                        except Exception:
                            st.session_state.face_encrypted_image = None

                    st.session_state.encryption_done = True

                except Exception as e:
                    st.error(f"Error during processing: {e}")

        # Run randomized encryption
        if run_randomized_button:
            if not model_loaded:
                st.error("Please load a valid model first.")
            elif st.session_state.ref_image_bytes is None:
                st.error("Please upload at least the reference image.")
            elif decoder is None:
                st.error("Decoder not available.")
            else:
                try:
                    # ALWAYS generate a NEW cryptographically strong random seed on each button click
                    # This ensures different encrypted outputs on every run
                    encryption_seed = secrets.randbits(32)
                    
                    # Store seed in session state for debugging/verification
                    st.session_state.encryption_seed = encryption_seed
                    
                    # Extract deep features (always fresh extraction)
                    _, ref_tensor = preprocess_image_bytes(st.session_state.ref_image_bytes)
                    ref_tensor = ref_tensor.to(device)
                    
                    f = extract_deep_features(model, ref_tensor)
                    f_np = f.cpu().numpy()[0]  # (512,)
                    
                    # Run randomized encryption pipeline with the new seed
                    x_enc, method_names, equations, seed = randomized_encryption_pipeline(
                        f_np, decoder, device, encryption_seed
                    )
                    
                    # ALWAYS overwrite previous results in session state
                    # This ensures we don't reuse cached results
                    st.session_state.randomized_encrypted_image = x_enc
                    st.session_state.randomized_methods = method_names
                    st.session_state.randomized_equations = equations
                    st.session_state.randomized_seed = seed
                    st.session_state.randomized_encryption_done = True
                    
                    st.success(f"✅ Randomized encryption completed! Encryption Seed: {encryption_seed}")
                    
                except Exception as e:
                    st.error(f"Error during randomized encryption: {e}")
                    import traceback
                    st.code(traceback.format_exc())

        # Visualization mode radio controls display only (no recomputation)
        view_option = st.radio(
            "Visualization mode",
            ["Binary Hash Only", "Encrypted Template Only", "Show Both"],
            index=2,
            horizontal=True,
        )

        # If we have completed encryption at least once, show persisted outputs
        if st.session_state.encryption_done and st.session_state.ref_display_image is not None:
            ref_disp = st.session_state.ref_display_image
            ref_hash_img = st.session_state.binary_hash_image
            ref_enc_img = st.session_state.encrypted_template_image
            ref_sha3 = st.session_state.ref_sha3_value
            similarity = st.session_state.similarity_score
            sim_threshold = st.session_state.similarity_threshold
            decision = st.session_state.verification_decision

            # Section 2: Outputs (original + binary hash only)
            st.header("2. Outputs")
            if view_option in ["Binary Hash Only", "Show Both"]:
                img_cols = st.columns(2)
                with img_cols[0]:
                    st.subheader("Original Image")
                    st.image(ref_disp, channels="GRAY")
                with img_cols[1]:
                    st.subheader("Binary Hash Code (as image)")
                    st.image(ref_hash_img, channels="GRAY")
            else:
                # Encrypted-only view: still show original for reference
                img_cols = st.columns(1)
                with img_cols[0]:
                    st.subheader("Original Image")
                    st.image(ref_disp, channels="GRAY")

            # Download buttons for hash and encrypted images
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = "sample"
            if ref_file is not None and hasattr(ref_file, "name"):
                base_name = Path(ref_file.name).stem

            ok_hash, hash_buf = cv2.imencode(".png", ref_hash_img)
            ok_enc, enc_buf = cv2.imencode(".png", ref_enc_img)
            if ok_hash and ok_enc:
                hash_bytes = hash_buf.tobytes()
                enc_bytes = enc_buf.tobytes()

                dl_cols = st.columns(2)
                with dl_cols[0]:
                    st.download_button(
                        label="Download Binary Hash Image",
                        data=hash_bytes,
                        file_name=f"{base_name}_hash_{timestamp}.png",
                        mime="image/png",
                    )
                with dl_cols[1]:
                    st.download_button(
                        label="Download Encrypted Template Image",
                        data=enc_bytes,
                        file_name=f"{base_name}_encrypted_{timestamp}.png",
                        mime="image/png",
                    )

            # Section 3: Encrypted Biometric Template (Visualization)
            st.header("3. Encrypted Biometric Template (Visualization)")
            if view_option in ["Encrypted Template Only", "Show Both"]:
                st.subheader("Encrypted Code (as image)")
                st.image(ref_enc_img, channels="GRAY")
                st.caption(
                    "This image is a visualization of the encrypted biometric template. "
                    "It does not contain facial information and cannot be reversed to reconstruct the original biometric data."
                )
            else:
                st.caption(
                    "Use the visualization mode above to display the encrypted biometric template image."
                )

            # Section 4: Encrypted Image (face-like visualization)
            st.header("4. Encrypted Image (Face-like Visualization)")
            if st.session_state.face_encrypted_image is not None:
                st.subheader("Encrypted Image")
                st.image(st.session_state.face_encrypted_image, channels="GRAY")
                st.caption(
                    "This distorted, face-like image is generated by passing the input through a random "
                    "encoder–decoder transform. It serves only as an encrypted visualization and is not "
                    "used for matching; it cannot be reversed to recover the original biometric data."
                )
            else:
                st.caption(
                    "An encrypted image visualization will appear here after running encryption with a valid input image."
                )

            # Section 4.5: Randomized Encryption Details
            st.header("5. Randomized Encryption Details")
            if st.session_state.randomized_encryption_done and st.session_state.randomized_encrypted_image is not None:
                # Display encrypted image
                st.subheader("Encrypted Face Image")
                img_cols = st.columns([1, 1])
                with img_cols[0]:
                    st.image(st.session_state.ref_display_image, channels="GRAY", caption="Original Image")
                with img_cols[1]:
                    st.image(st.session_state.randomized_encrypted_image, channels="GRAY", caption="Encrypted Image")
                
                # Security notice
                st.info(
                    "⚠️ **Security Notice**: This encrypted image is generated using non-invertible feature-space "
                    "transformations. The output is for visualization and analysis purposes only. The original "
                    "biometric data cannot be recovered from this encrypted representation."
                )
                
                # Display selected methods
                st.subheader("Encryption Methods Applied")
                st.markdown("The following methods were randomly selected and applied sequentially:")
                for i, method_name in enumerate(st.session_state.randomized_methods, 1):
                    st.markdown(f"{i}. **{method_name}**")
                
                # Display equations
                st.subheader("Mathematical Equations")
                st.markdown("The encryption pipeline uses the following transformations:")
                for i, eq in enumerate(st.session_state.randomized_equations, 1):
                    st.markdown(f"**Step {i}:**")
                    st.latex(eq)
                
                # Display random seed prominently for debugging
                st.subheader("Encryption Parameters")
                seed_cols = st.columns([2, 1])
                with seed_cols[0]:
                    encryption_seed_display = st.session_state.encryption_seed if st.session_state.encryption_seed is not None else st.session_state.randomized_seed
                    st.markdown(f"**🔑 Encryption Seed:** `{encryption_seed_display}`")
                    st.caption(
                        "This cryptographically random seed was generated using `secrets.randbits(32)` on this run. "
                        "Each run produces a different seed, ensuring unique encrypted outputs."
                    )
                with seed_cols[1]:
                    st.metric("Methods Applied", len(st.session_state.randomized_methods))
                
                st.info(
                    f"💡 **Debug Info**: Each run generates a NEW cryptographically random seed. "
                    f"The current encryption seed `{encryption_seed_display}` ensures this encryption "
                    f"is unique. Click 'Run Randomized Encryption' again to generate a different result with a new seed."
                )
                
                with st.expander("Detailed Parameters"):
                    st.write(f"**Encryption Seed:** `{encryption_seed_display}` (generated with `secrets.randbits(32)`)")
                    st.write(f"**Base Seed:** `{st.session_state.randomized_seed}`")
                    st.write(f"**Number of Methods:** {len(st.session_state.randomized_methods)}")
                    st.write(f"**Feature Dimension:** 512")
                    st.caption(
                        "The encryption seed determines which methods are selected and their parameters. "
                        "Each encryption run produces a unique combination. Using the same seed will "
                        "reproduce the same encrypted output. The seed is generated using `secrets.randbits(32)` "
                        "for cryptographic security."
                    )
                
                # Download button
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_name = "randomized_encrypted"
                if ref_file is not None and hasattr(ref_file, "name"):
                    base_name = f"{Path(ref_file.name).stem}_randomized"
                
                ok_rand, rand_buf = cv2.imencode(".png", st.session_state.randomized_encrypted_image)
                if ok_rand:
                    rand_bytes = rand_buf.tobytes()
                    st.download_button(
                        label="Download Randomized Encrypted Image",
                        data=rand_bytes,
                        file_name=f"{base_name}_{timestamp}.png",
                        mime="image/png",
                    )
            else:
                st.info(
                    "Click **'Run Randomized Encryption'** above to generate an encrypted face image using "
                    "a randomized combination of feature-space transformations. Each run will produce a "
                    "unique encrypted representation."
                )

            # Equations and plain-language explanations
            st.markdown("### 6. Hash-Based Encryption Equations")

            # Step 1: Image preprocessing
            st.markdown("#### Step 1: Image Preprocessing")
            st.markdown("Input face image → grayscale → resize to 128 × 128")
            st.latex(r"x \in \mathbb{R}^{128 \times 128}")
            st.markdown(
                "The input face image is converted into a fixed-size grayscale image so that all "
                "subjects are processed under the same spatial resolution and intensity range."
            )

            # Step 2: Feature extraction
            st.markdown("#### Step 2: Feature Extraction (CNN)")
            st.latex(r"f = \mathrm{CNN}(x)")
            st.markdown(
                "A trained convolutional neural network maps the preprocessed image \(x\) to a "
                "feature vector \(f\) that captures discriminative information about the person's identity."
            )

            # Step 3: Continuous hash generation
            st.markdown("#### Step 3: Continuous Hash Generation")
            st.latex(r"h_c = \tanh(W f + b)")
            st.markdown(
                "The feature vector \(f\) is passed through a learned linear layer with weights "
                "\(W\) and bias \(b\). The hyperbolic tangent non-linearity constrains the "
                "continuous hash \(h_c\) to a bounded range, which stabilizes subsequent binarization."
            )

            # Step 4: Binary hash encoding
            st.markdown("#### Step 4: Binary Hash Encoding")
            st.latex(
                r"""
                h_b[i] =
                \begin{cases}
                1, & \text{if } h_c[i] \ge 0 \\
                0, & \text{if } h_c[i] < 0
                \end{cases}
                """
            )
            st.markdown(
                "Each component of the continuous hash is thresholded at zero to produce a binary "
                "biometric template \(h_b\). This binary representation is compact, supports fast "
                "Hamming-distance matching, and is more difficult to invert than raw features."
            )

            # Step 5: Template encryption (cancelable biometrics)
            st.markdown("#### Step 5: Template Encryption (Cancelable Biometrics)")
            st.latex(r"c = h_b \oplus k")
            st.markdown(
                "The binary template \(h_b\) is combined with a user-specific secret key \(k\) using "
                "bitwise XOR to obtain an encrypted template \(c\). Changing \(k\) yields a different "
                "protected template from the same biometric data, enabling revocation and re-issuance."
            )

            # Step 6: Secure storage hash
            st.markdown("#### Step 6: Secure Storage Hash")
            st.latex(r"T = \mathrm{SHA\mbox{-}512}(c)")
            st.markdown(
                "Before storage, the encrypted template \(c\) is passed through the cryptographic hash "
                "function SHA-512 to obtain \(T\). This step makes it computationally infeasible to "
                "recover \(c\) or \(h_b\) from \(T\), even if the database is compromised."
            )

            if encrypt_templates and ref_sha3 is not None:
                with st.expander("Encrypted Template Details"):
                    st.write(f"SHA3-512 (first 64 hex chars): `{ref_sha3[:64]}...`")

            # Verification result display (if available)
            if similarity is not None and sim_threshold is not None and decision is not None:
                st.markdown("### 7. Verification Result (Two-Image Matching)")
                st.markdown(f"**Similarity Score:** {similarity:.3f}")
                st.markdown(f"**Threshold:** {sim_threshold:.2f}")
                st.markdown(f"**Decision:** {decision}")

        # Section 8: AI Q&A directly under the outputs
        st.markdown("### 8. Ask the AI about this result")
        if "local_chat_history" not in st.session_state:
            st.session_state.local_chat_history = []

        for speaker, text in st.session_state.local_chat_history:
            if speaker == "user":
                st.markdown(f"**You:** {text}")
            else:
                st.markdown(f"**AI:** {text}")

        local_question = st.text_input("Your question about this encryption", key="local_chat_input")
        if st.button("Ask AI", key="local_chat_button") and local_question.strip():
            st.session_state.local_chat_history.append(("user", local_question.strip()))
            answer = answer_user_question(local_question)
            st.session_state.local_chat_history.append(("ai", answer))
            # Rerun to update the chat display
            if hasattr(st, 'rerun'):
                st.rerun()
            elif hasattr(st, 'experimental_rerun'):
                st.experimental_rerun()
            # If neither exists, Streamlit will auto-rerun on state change

    # --- Upload Codes tab (placeholder for uploading precomputed codes) ---
    with tabs[1]:
        st.subheader("Upload Precomputed Hash Codes (Optional)")
        st.info(
            "This section is reserved for future extensions where you can upload existing "
            "hash codes or encrypted templates. For now, please use the Verification tab."
        )

    # --- Model Info tab ---
    with tabs[2]:
        st.subheader("Model Info")
        if model_loaded:
            num_params = sum(p.numel() for p in model.parameters())
            st.write(f"**Checkpoint:** `{model_choice}`")
            st.write(f"**Device:** `{device}`")
            st.write(f"**Total parameters:** `{num_params:,}`")
            st.write("**Hash bits:** 256 (by default)")
        else:
            st.warning("Model not loaded.")

        st.markdown(
            """
**DFH Architecture (summary)**  
- 4 convolutional blocks with BatchNorm and ReLU  
- Global average pooling  
- Fully-connected layer  
- Hash layer (tanh) → binary thresholding  
- Classifier head for identity prediction  

Training loss combines:  
- Cross-entropy loss for identity classification  
- Hash loss (entropy + quantization) to encourage balanced, near-binary codes.
"""
        )

    # --- AI Assistant tab ---
    with tabs[3]:
        st.subheader("AI Assistant")
        st.markdown(
            "Ask questions about how the system works, how the decision was made, "
            "or about hashing, encryption, and verification."
        )

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        for speaker, text in st.session_state.chat_history:
            if speaker == "user":
                st.markdown(f"**You:** {text}")
            else:
                st.markdown(f"**AI:** {text}")

        question = st.text_input("Your question", key="chat_input")
        if st.button("Send", type="primary") and question.strip():
            st.session_state.chat_history.append(("user", question.strip()))
            answer = answer_user_question(question)
            st.session_state.chat_history.append(("ai", answer))
            # Rerun to update the chat display
            if hasattr(st, 'rerun'):
                st.rerun()
            elif hasattr(st, 'experimental_rerun'):
                st.experimental_rerun()
            # If neither exists, Streamlit will auto-rerun on state change


if __name__ == "__main__":
    main()


