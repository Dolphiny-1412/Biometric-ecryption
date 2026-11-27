"""
Streamlit User Interface for Biometric Encryption System
Inspired by WiFaKey paper - simplified classical implementation
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import io
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import Preprocessor
from segmentation import FaceDetector
from feature_extraction import PCAExtractor
from key_generation import BiometricKeyGenerator
from encryption import AESEncryptor
from evaluation import PerformanceEvaluator
from utils import Visualizer, DataLoader


# Page configuration
st.set_page_config(
    page_title="WiFaKey: Biometric Encryption System",
    page_icon="🔐",
    layout="wide"
)

# Initialize session state
if 'pca_model' not in st.session_state:
    st.session_state.pca_model = None
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = Preprocessor(target_size=(100, 100))
if 'face_detector' not in st.session_state:
    st.session_state.face_detector = FaceDetector()
if 'key_generator' not in st.session_state:
    st.session_state.key_generator = BiometricKeyGenerator(key_length=256)
if 'trained' not in st.session_state:
    st.session_state.trained = False


def main():
    st.title("🔐 WiFaKey: Biometric Encryption System")
    st.markdown("*Generating Cryptographic Keys from Face Images*")
    st.markdown("---")
    
    # Sidebar navigation
    page = st.sidebar.selectbox(
        "Navigation",
        ["Home", "Train Model", "Face Recognition", "Key Generation", "Encryption/Decryption", "Performance Evaluation"]
    )
    
    if page == "Home":
        show_home()
    elif page == "Train Model":
        show_train_model()
    elif page == "Face Recognition":
        show_face_recognition()
    elif page == "Key Generation":
        show_key_generation()
    elif page == "Encryption/Decryption":
        show_encryption()
    elif page == "Performance Evaluation":
        show_evaluation()


def show_home():
    """Home page with project information."""
    st.header("Welcome to WiFaKey Biometric Encryption System")
    
    st.markdown("""
    This system implements a complete biometric encryption pipeline using classical image processing techniques,
    inspired by the WiFaKey research paper.
    
    ### System Overview:
    - **Face Detection**: Haar Cascade-based face detection and segmentation
    - **Feature Extraction**: PCA (Eigenfaces) for dimensionality reduction
    - **Key Generation**: Converts PCA features to binary keys via quantization
    - **Encryption**: AES encryption using biometric keys
    - **Recognition**: Feature matching using Euclidean/Hamming distance
    - **Evaluation**: FAR, FRR, accuracy, and EER metrics
    
    ### How to Use:
    1. **Train Model**: Load training images and train the PCA model
    2. **Face Recognition**: Upload a face image to extract features
    3. **Key Generation**: Generate cryptographic keys from face features
    4. **Encryption/Decryption**: Encrypt/decrypt data using face-based keys
    5. **Performance Evaluation**: Evaluate system performance metrics
    """)


def show_train_model():
    """Train PCA model on face images."""
    st.header("Train PCA Model")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Configuration")
        dataset_type = st.radio(
            "Dataset Type",
            ["ORL Dataset", "Custom Directory"]
        )
        
        if dataset_type == "ORL Dataset":
            dataset_path = st.text_input("ORL Dataset Path", "data/orl_faces")
        else:
            dataset_path = st.text_input("Image Directory Path", "data/images")
        
        n_components = st.slider("Number of PCA Components", 10, 200, 50)
        target_size = st.slider("Target Face Size", 50, 200, 100)
        
        if st.button("Load and Train", type="primary"):
            with st.spinner("Loading images and training model..."):
                try:
                    # Load images
                    if dataset_type == "ORL Dataset":
                        images = DataLoader.load_orl_dataset(dataset_path)
                    else:
                        images = DataLoader.load_images_from_directory(dataset_path)
                    
                    if len(images) == 0:
                        st.error("No images found! Please check the path.")
                        return
                    
                    st.success(f"Loaded {len(images)} images")
                    
                    # Update preprocessor
                    st.session_state.preprocessor = Preprocessor(target_size=(target_size, target_size))
                    
                    # Process images
                    processed_images = []
                    progress_bar = st.progress(0)
                    for idx, (filepath, image) in enumerate(images):
                        # Detect and extract face
                        face = st.session_state.face_detector.detect_and_extract(
                            image, target_size=(target_size, target_size)
                        )
                        if face is not None:
                            # Preprocess
                            processed = st.session_state.preprocessor.preprocess(
                                face, normalize_method='minmax'
                            )
                            processed_images.append(processed.flatten())
                        progress_bar.progress((idx + 1) / len(images))
                    
                    if len(processed_images) == 0:
                        st.error("No faces detected in images!")
                        return
                    
                    st.info(f"Successfully processed {len(processed_images)} faces")
                    
                    # Train PCA
                    pca_model = PCAExtractor(n_components=n_components)
                    pca_model.fit(processed_images)
                    st.session_state.pca_model = pca_model
                    st.session_state.trained = True
                    
                    st.success("Model trained successfully!")
                    
                    # Show explained variance
                    explained_var = pca_model.get_explained_variance()
                    st.write(f"**Total Variance Explained**: {explained_var.sum():.2%}")
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    with col2:
        if st.session_state.trained and st.session_state.pca_model:
            st.subheader("Model Information")
            st.write(f"**Components**: {st.session_state.pca_model.n_components}")
            st.write(f"**Status**: Trained ✓")
            
            explained_var = st.session_state.pca_model.get_explained_variance()
            st.write(f"**Variance Explained**: {explained_var.sum():.2%}")
            
            # Display eigenfaces
            if st.button("Show Eigenfaces"):
                eigenfaces = st.session_state.pca_model.get_eigenfaces(n_faces=10)
                mean_face = st.session_state.pca_model.get_mean_face()
                
                st.subheader("Mean Face")
                st.image(mean_face, use_container_width=True)
                
                st.subheader("Top 10 Eigenfaces")
                cols = st.columns(5)
                for i, eigenface in enumerate(eigenfaces[:10]):
                    with cols[i % 5]:
                        # Normalize for display
                        eigenface_display = (eigenface - eigenface.min()) / (eigenface.max() - eigenface.min() + 1e-8)
                        st.image(eigenface_display, caption=f"Eigenface {i+1}")


def show_face_recognition():
    """Face recognition interface."""
    st.header("Face Recognition")
    
    if not st.session_state.trained:
        st.warning("⚠️ Please train the model first!")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Face Image")
        uploaded_file = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file is not None:
            # Load image
            image = Image.open(uploaded_file)
            image_array = np.array(image)
            
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            if st.button("Extract Features", type="primary"):
                with st.spinner("Processing image..."):
                    try:
                        # Detect and extract face
                        face = st.session_state.face_detector.detect_and_extract(
                            image_array, target_size=(100, 100)
                        )
                        
                        if face is None:
                            st.error("No face detected in image!")
                            return
                        
                        st.image(face, caption="Detected Face", use_container_width=True)
                        
                        # Preprocess
                        processed = st.session_state.preprocessor.preprocess(
                            face, normalize_method='minmax'
                        )
                        
                        # Extract features
                        features = st.session_state.pca_model.transform_single(processed)
                        
                        st.session_state.current_features = features
                        st.session_state.current_face = face
                        
                        st.success("Features extracted successfully!")
                        st.write(f"**Feature Vector Shape**: {features.shape}")
                        st.write(f"**Feature Range**: [{features.min():.3f}, {features.max():.3f}]")
                        
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
    
    with col2:
        st.subheader("Recognition Results")
        
        if 'current_features' in st.session_state:
            st.info("✓ Features extracted. Use these for key generation or matching.")
            
            # Show feature statistics
            features = st.session_state.current_features
            st.write("**Feature Statistics:**")
            st.write(f"- Mean: {features.mean():.4f}")
            st.write(f"- Std: {features.std():.4f}")
            st.write(f"- Min: {features.min():.4f}")
            st.write(f"- Max: {features.max():.4f}")


def show_key_generation():
    """Key generation interface."""
    st.header("Biometric Key Generation")
    
    if not st.session_state.trained:
        st.warning("⚠️ Please train the model first!")
        return
    
    st.subheader("Generate Key from Face Image")
    
    uploaded_file = st.file_uploader("Upload face image for key generation", type=['jpg', 'jpeg', 'png'])
    
    col1, col2 = st.columns(2)
    
    with col1:
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            image_array = np.array(image)
            st.image(image, caption="Input Image", use_container_width=True)
    
    with col2:
        quantization_method = st.selectbox("Quantization Method", ["uniform", "adaptive"])
        key_length = st.selectbox("Key Length", [128, 256], index=1)
        
        if st.button("Generate Key", type="primary"):
            with st.spinner("Generating key..."):
                try:
                    # Update key generator
                    st.session_state.key_generator = BiometricKeyGenerator(
                        key_length=key_length
                    )
                    
                    # Detect and extract face
                    face = st.session_state.face_detector.detect_and_extract(
                        image_array, target_size=(100, 100)
                    )
                    
                    if face is None:
                        st.error("No face detected!")
                        return
                    
                    st.image(face, caption="Detected Face", use_container_width=True)
                    
                    # Preprocess
                    processed = st.session_state.preprocessor.preprocess(
                        face, normalize_method='minmax'
                    )
                    
                    # Extract features
                    features = st.session_state.pca_model.transform_single(processed)
                    
                    # Generate key
                    key = st.session_state.key_generator.generate_key(
                        features, method=quantization_method
                    )
                    
                    st.session_state.generated_key = key
                    
                    st.success("Key generated successfully!")
                    st.code(key.hex(), language=None)
                    st.write(f"**Key Length**: {len(key)} bytes ({len(key) * 8} bits)")
                    
                    # Calculate entropy
                    entropy = st.session_state.key_generator.get_key_entropy(key)
                    st.write(f"**Key Entropy**: {entropy:.2f} bits")
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")


def show_encryption():
    """Encryption/Decryption interface."""
    st.header("Encryption/Decryption")
    
    if not st.session_state.trained:
        st.warning("⚠️ Please train the model first!")
        return
    
    tab1, tab2 = st.tabs(["Encrypt", "Decrypt"])
    
    with tab1:
        st.subheader("Encrypt Data")
        
        if 'generated_key' not in st.session_state:
            st.warning("⚠️ Please generate a key first!")
        else:
            plaintext = st.text_area("Enter text to encrypt", height=100)
            
            if st.button("Encrypt", type="primary"):
                try:
                    encryptor = AESEncryptor(st.session_state.generated_key)
                    ciphertext, iv = encryptor.encrypt(plaintext)
                    
                    st.success("Encryption successful!")
                    st.text_area("Ciphertext (hex)", ciphertext.hex(), height=100)
                    st.text_area("IV (hex)", iv.hex(), height=50)
                    
                    st.session_state.last_ciphertext = ciphertext
                    st.session_state.last_iv = iv
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    with tab2:
        st.subheader("Decrypt Data")
        
        if 'generated_key' not in st.session_state:
            st.warning("⚠️ Please generate a key first!")
        else:
            ciphertext_hex = st.text_area("Enter ciphertext (hex)", height=100)
            iv_hex = st.text_area("Enter IV (hex)", height=50)
            
            if st.button("Decrypt", type="primary"):
                try:
                    ciphertext = bytes.fromhex(ciphertext_hex)
                    iv = bytes.fromhex(iv_hex)
                    
                    encryptor = AESEncryptor(st.session_state.generated_key)
                    plaintext = encryptor.decrypt(ciphertext, iv)
                    
                    st.success("Decryption successful!")
                    st.text_area("Decrypted Text", plaintext.decode('utf-8'), height=100)
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")


def show_evaluation():
    """Performance evaluation interface."""
    st.header("Performance Evaluation")
    
    if not st.session_state.trained:
        st.warning("⚠️ Please train the model first!")
        return
    
    st.subheader("Load Test Dataset")
    dataset_path = st.text_input("Test Dataset Path", "data/orl_faces")
    distance_metric = st.selectbox("Distance Metric", ["euclidean", "hamming", "cosine"])
    
    if st.button("Evaluate Performance", type="primary"):
        with st.spinner("Evaluating system..."):
            try:
                # Load images
                images = DataLoader.load_orl_dataset(dataset_path)
                subjects = DataLoader.organize_by_subject(images)
                
                # Process all images
                subject_features = {}
                progress_bar = st.progress(0)
                total = len(images)
                processed = 0
                
                for subject_id, subject_images in subjects.items():
                    features_list = []
                    for filepath, image in subject_images:
                        face = st.session_state.face_detector.detect_and_extract(
                            image, target_size=(100, 100)
                        )
                        if face is not None:
                            processed_img = st.session_state.preprocessor.preprocess(
                                face, normalize_method='minmax'
                            )
                            features = st.session_state.pca_model.transform_single(processed_img)
                            features_list.append(features)
                        processed += 1
                        progress_bar.progress(processed / total)
                    if features_list:
                        subject_features[subject_id] = features_list
                
                # Create genuine and impostor pairs
                evaluator = PerformanceEvaluator()
                genuine_pairs = []
                impostor_pairs = []
                
                subject_ids = list(subject_features.keys())
                for subject_id in subject_ids:
                    features = subject_features[subject_id]
                    # Genuine pairs (same subject)
                    for i in range(len(features)):
                        for j in range(i + 1, min(i + 3, len(features))):
                            genuine_pairs.append((features[i], features[j]))
                    
                    # Impostor pairs (different subjects)
                    for other_id in subject_ids:
                        if other_id != subject_id:
                            other_features = subject_features[other_id]
                            for feat1 in features[:2]:
                                for feat2 in other_features[:2]:
                                    impostor_pairs.append((feat1, feat2))
                
                # Evaluate
                metrics = evaluator.evaluate_system(
                    genuine_pairs, impostor_pairs, distance_metric=distance_metric
                )
                
                # Display results
                st.success("Evaluation complete!")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("FAR", f"{metrics['FAR']:.4f}")
                with col2:
                    st.metric("FRR", f"{metrics['FRR']:.4f}")
                with col3:
                    st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
                with col4:
                    st.metric("EER", f"{metrics['EER']:.4f}")
                
                st.write(f"**Threshold**: {metrics['threshold']:.4f}")
                st.write(f"**Genuine Pairs**: {metrics['total_genuine']}")
                st.write(f"**Impostor Pairs**: {metrics['total_impostor']}")
                
            except Exception as e:
                st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()


