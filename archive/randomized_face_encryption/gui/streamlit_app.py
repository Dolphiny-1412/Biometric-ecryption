"""
Streamlit GUI for Randomized Face Encryption System
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.randomness import SecureRandomGenerator
from src.preprocessing import preprocess_image
from src.feature_extraction import extract_features, SimpleCNNFeatureExtractor
from src.encryption_methods import apply_randomized_encryption
from src.hash_generation import generate_hash, visualize_binary_hash, HashGenerator
from src.cancelable_encryption import encrypt_template
from src.face_like_generator import generate_face_like_image
from src.visualization import visualize_encryption_results

# Page configuration
st.set_page_config(
    page_title="Randomized Face Encryption",
    page_icon="🔐",
    layout="wide"
)

# Title
st.title("🔐 Randomized Multi-Layer Face Encryption System")
st.markdown("**Cancelable Biometrics with Face-Like Visual Obfuscation**")
st.markdown("---")

# Sidebar
st.sidebar.header("Configuration")
st.sidebar.markdown("### Encryption Settings")
hash_bits = st.sidebar.slider("Hash Bits", 128, 512, 256, step=64)
min_methods = st.sidebar.slider("Minimum Encryption Methods", 3, 5, 4)
device = st.sidebar.selectbox("Device", ["cpu", "cuda"], index=0 if not st.sidebar.checkbox("Use GPU", value=False) else 1)

# File upload
st.header("📤 Input")
uploaded_file = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    # Display original image
    image = Image.open(uploaded_file)
    st.image(image, caption="Original Image", width=256)
    
    # Encrypt button
    if st.button("🔒 Encrypt Face Image", type="primary"):
        with st.spinner("Encrypting image... This may take a moment."):
            # Initialize random generator
            rng = SecureRandomGenerator()
            
            # Get seed info
            seed_info = rng.get_seed_info()
            
            # Preprocess image
            image_array = np.array(image)
            preprocessed = preprocess_image(image_array, target_size=(128, 128))
            
            # Extract features
            feature_extractor = SimpleCNNFeatureExtractor(output_dim=512)
            features = extract_features(preprocessed, model=feature_extractor, device=device)
            
            # Apply randomized encryption
            encrypted_features, encryption_log = apply_randomized_encryption(
                features, rng, min_methods=min_methods
            )
            
            # Generate hash
            hash_generator = HashGenerator(input_dim=len(encrypted_features), hash_bits=hash_bits)
            continuous_hash, binary_hash = generate_hash(
                encrypted_features, model=hash_generator, device=device
            )
            
            # Encrypt template
            encrypted_template, template_hash, xor_key, template_params = encrypt_template(
                binary_hash, rng
            )
            
            # Generate face-like image
            face_like_image, face_like_params = generate_face_like_image(
                preprocessed, rng, device=device
            )
            
            # Visualize binary hash
            binary_hash_image = visualize_binary_hash(binary_hash, image_size=(16, 16))
            
            # Visualize encrypted template
            encrypted_template_image = visualize_binary_hash(
                encrypted_template, image_size=(16, 16)
            )
            
            # Store results in session state
            st.session_state['results'] = {
                'original_image': preprocessed,
                'binary_hash_image': binary_hash_image,
                'encrypted_template_image': encrypted_template_image,
                'face_like_image': face_like_image,
                'seed_info': seed_info,
                'encryption_log': encryption_log,
                'template_params': template_params,
                'face_like_params': face_like_params,
                'continuous_hash': continuous_hash,
                'binary_hash': binary_hash,
                'template_hash': template_hash
            }
    
    # Display results if available
    if 'results' in st.session_state:
        results = st.session_state['results']
        
        st.markdown("---")
        st.header("📊 Encryption Results")
        
        # Create visualization
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(results['original_image'], use_container_width=True, clamp=True)
        
        with col2:
            st.subheader("Binary Hash Code (16×16)")
            st.image(results['binary_hash_image'], use_container_width=True, clamp=True)
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("Encrypted Biometric Template")
            st.image(results['encrypted_template_image'], use_container_width=True, clamp=True)
        
        with col4:
            st.subheader("Face-Like Encrypted Image")
            st.image(results['face_like_image'], use_container_width=True, clamp=True)
        
        # Encryption log
        st.markdown("---")
        st.header("📋 Dynamic Encryption Log")
        
        # Seed information
        st.subheader("🔑 Random Seed Information")
        seed_info = results['seed_info']
        st.text(f"Timestamp: {seed_info['timestamp']:.6f}")
        st.text(f"Process ID: {seed_info['process_id']}")
        st.text(f"Thread ID: {seed_info['thread_id']}")
        st.text(f"Master Seed (hex, first 64 chars): {seed_info['master_seed_hex']}")
        
        # Encryption methods
        st.subheader("🔐 Selected Encryption Methods")
        encryption_log = results['encryption_log']
        st.text(f"Methods Applied: {', '.join(encryption_log['selected_methods'])}")
        st.text(f"Order: {' → '.join(encryption_log['method_order'])}")
        
        # Method parameters
        st.subheader("📐 Method Parameters")
        for method_id, params in encryption_log['method_params'].items():
            with st.expander(f"Method {method_id} Parameters"):
                for key, value in params.items():
                    if isinstance(value, float):
                        st.text(f"{key}: {value:.6f}")
                    elif isinstance(value, list):
                        st.text(f"{key}: {value[:10]}..." if len(value) > 10 else f"{key}: {value}")
                    else:
                        st.text(f"{key}: {value}")
        
        # Template encryption parameters
        st.subheader("🔒 Template Encryption Parameters")
        template_params = results['template_params']
        st.text(f"Key Length: {template_params['key_length']} bits")
        st.text(f"Key Hamming Weight: {template_params['key_hamming_weight']}")
        st.text(f"Encrypted Template Hamming Weight: {template_params['encrypted_hamming_weight']}")
        st.text(f"SHA-512 Hash (first 64 chars): {template_params['template_hash'][:64]}...")
        st.text(f"Full SHA-512 Hash: {template_params['template_hash']}")
        
        # Face-like image parameters
        st.subheader("🎭 Face-Like Image Parameters")
        face_like_params = results['face_like_params']
        for key, value in face_like_params.items():
            if isinstance(value, float):
                st.text(f"{key}: {value:.6f}")
            else:
                st.text(f"{key}: {value}")
        
        # Hash statistics
        st.subheader("📈 Hash Statistics")
        continuous_hash = results['continuous_hash']
        binary_hash = results['binary_hash']
        st.text(f"Continuous Hash Range: [{np.min(continuous_hash):.4f}, {np.max(continuous_hash):.4f}]")
        st.text(f"Continuous Hash Mean: {np.mean(continuous_hash):.4f}")
        st.text(f"Binary Hash Hamming Weight: {np.sum(binary_hash)}/{len(binary_hash)}")
        st.text(f"Binary Hash Density: {np.mean(binary_hash):.4f}")
        
        # Download results
        st.markdown("---")
        st.subheader("💾 Save Results")
        if st.button("Save All Results"):
            # Save images
            import matplotlib
            matplotlib.use('Agg')
            fig = visualize_encryption_results(
                results['original_image'],
                results['binary_hash_image'],
                results['encrypted_template_image'],
                results['face_like_image']
            )
            fig.savefig("encryption_results.png", dpi=150, bbox_inches='tight')
            st.success("Results saved to encryption_results.png")
            
            # Save encryption log as JSON
            import json
            log_data = {
                'seed_info': {k: str(v) for k, v in seed_info.items()},
                'encryption_log': encryption_log,
                'template_params': template_params,
                'face_like_params': face_like_params,
                'hash_stats': {
                    'continuous_hash_range': [float(np.min(continuous_hash)), float(np.max(continuous_hash))],
                    'continuous_hash_mean': float(np.mean(continuous_hash)),
                    'binary_hash_hamming_weight': int(np.sum(binary_hash)),
                    'binary_hash_density': float(np.mean(binary_hash))
                }
            }
            with open("encryption_log.json", "w") as f:
                json.dump(log_data, f, indent=2)
            st.success("Encryption log saved to encryption_log.json")

else:
    st.info("👆 Please upload a face image to begin encryption.")
    st.markdown("""
    ### How to Use:
    1. Upload a face image (JPG, PNG, or BMP format)
    2. Configure encryption settings in the sidebar (optional)
    3. Click "Encrypt Face Image" button
    4. View encrypted outputs and encryption log
    5. Save results if needed
    
    ### Features:
    - ✅ Different outputs on every execution
    - ✅ Multiple randomized encryption methods
    - ✅ Non-invertible encryption
    - ✅ Cancelable biometric templates
    - ✅ Face-like visual obfuscation
    - ✅ Dynamic parameter logging
    """)

