"""
GUI Application for Testing Biometric Encryption System
Allows testing of the entire DFH pipeline: model loading, hash generation, encryption, and verification.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image, ImageTk
import os
import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from dfh_model import DFHModel
from hash_encrypt import (
    generate_secret_key,
    xor_encrypt,
    sha3_hash,
    encrypt_template
)

try:
    from Crypto.Hash import SHA3_512
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False
    messagebox.showwarning(
        "Warning",
        "pycryptodome not installed. Encryption features will be limited.\n"
        "Install with: pip install pycryptodome"
    )


class BiometricEncryptionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Biometric Encryption System - DFH Testing")
        self.root.geometry("1200x800")
        self.root.configure(bg='#f0f0f0')
        
        # State variables
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = None
        self.image1_path = None
        self.image2_path = None
        self.hash1 = None
        self.hash2 = None
        self.encrypted_hash1 = None
        self.encrypted_hash2 = None
        self.secret_key = None
        self.num_classes = 100
        self.hash_bits = 256
        
        # Placeholders for visualization images (keep references)
        self.hash_photo = None
        self.encrypted_photo = None

        # Create UI
        self.create_widgets()
        
        # Status
        self.update_status("Ready. Load a model to begin.")
    
    def create_widgets(self):
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(
            main_frame,
            text="🔐 Biometric Encryption System - DFH Testing",
            font=("Arial", 16, "bold")
        )
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Left panel - Controls
        left_panel = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        left_panel.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Model loading section
        model_frame = ttk.LabelFrame(left_panel, text="1. Model Loading", padding="10")
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(
            model_frame,
            text="Load Model",
            command=self.load_model
        ).pack(fill=tk.X, pady=5)
        
        self.model_status_label = ttk.Label(
            model_frame,
            text="No model loaded",
            foreground="red"
        )
        self.model_status_label.pack(pady=5)
        
        # Image selection section
        image_frame = ttk.LabelFrame(left_panel, text="2. Image Selection", padding="10")
        image_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(
            image_frame,
            text="Select Image 1 (Enrollment)",
            command=lambda: self.select_image(1)
        ).pack(fill=tk.X, pady=5)
        
        self.image1_label = ttk.Label(
            image_frame,
            text="No image selected",
            foreground="gray"
        )
        self.image1_label.pack(pady=2)
        
        ttk.Button(
            image_frame,
            text="Select Image 2 (Verification)",
            command=lambda: self.select_image(2)
        ).pack(fill=tk.X, pady=5)
        
        self.image2_label = ttk.Label(
            image_frame,
            text="No image selected",
            foreground="gray"
        )
        self.image2_label.pack(pady=2)
        
        # Hash generation section
        hash_frame = ttk.LabelFrame(left_panel, text="3. Hash Generation", padding="10")
        hash_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(
            hash_frame,
            text="Generate Hash Codes",
            command=self.generate_hashes
        ).pack(fill=tk.X, pady=5)
        
        self.hash_status_label = ttk.Label(
            hash_frame,
            text="No hashes generated",
            foreground="gray"
        )
        self.hash_status_label.pack(pady=5)
        
        # Encryption section
        encrypt_frame = ttk.LabelFrame(left_panel, text="4. Encryption", padding="10")
        encrypt_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(
            encrypt_frame,
            text="Encrypt Hash Codes",
            command=self.encrypt_hashes
        ).pack(fill=tk.X, pady=5)
        
        self.encrypt_status_label = ttk.Label(
            encrypt_frame,
            text="Not encrypted",
            foreground="gray"
        )
        self.encrypt_status_label.pack(pady=5)
        
        # Verification section
        verify_frame = ttk.LabelFrame(left_panel, text="5. Verification", padding="10")
        verify_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(
            verify_frame,
            text="Verify Match",
            command=self.verify_match
        ).pack(fill=tk.X, pady=5)
        
        self.verify_result_label = ttk.Label(
            verify_frame,
            text="Not verified",
            foreground="gray",
            font=("Arial", 10, "bold")
        )
        self.verify_result_label.pack(pady=5)
        
        # Right panel - Display
        right_panel = ttk.Frame(main_frame)
        right_panel.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(1, weight=1)
        
        # Images display
        images_frame = ttk.LabelFrame(right_panel, text="Images", padding="10")
        images_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        images_frame.columnconfigure(0, weight=1)
        images_frame.columnconfigure(1, weight=1)
        
        # Image 1 display
        img1_frame = ttk.Frame(images_frame)
        img1_frame.grid(row=0, column=0, padx=5)
        
        ttk.Label(img1_frame, text="Image 1 (Enrollment)").pack()
        self.image1_canvas = tk.Canvas(img1_frame, width=200, height=200, bg="white")
        self.image1_canvas.pack(pady=5)
        
        # Image 2 display
        img2_frame = ttk.Frame(images_frame)
        img2_frame.grid(row=0, column=1, padx=5)
        
        ttk.Label(img2_frame, text="Image 2 (Verification)").pack()
        self.image2_canvas = tk.Canvas(img2_frame, width=200, height=200, bg="white")
        self.image2_canvas.pack(pady=5)

        # Code visualization (hash + encrypted code as images)
        codes_frame = ttk.LabelFrame(right_panel, text="Code Visualization", padding="10")
        codes_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        codes_frame.columnconfigure(0, weight=1)
        codes_frame.columnconfigure(1, weight=1)

        hash_frame = ttk.Frame(codes_frame)
        hash_frame.grid(row=0, column=0, padx=5)
        ttk.Label(hash_frame, text="Binary Hash Code").pack()
        self.hash_canvas = tk.Canvas(hash_frame, width=200, height=200, bg="white")
        self.hash_canvas.pack(pady=5)

        enc_frame = ttk.Frame(codes_frame)
        enc_frame.grid(row=0, column=1, padx=5)
        ttk.Label(enc_frame, text="Encrypted Code").pack()
        self.encrypted_canvas = tk.Canvas(enc_frame, width=200, height=200, bg="white")
        self.encrypted_canvas.pack(pady=5)
        
        # Results + explanation + chatbot
        results_frame = ttk.LabelFrame(right_panel, text="Results, Explanation & AI Chat", padding="10")
        results_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=3)
        results_frame.rowconfigure(1, weight=2)
        
        # Text widget with scrollbar
        text_frame = ttk.Frame(results_frame)
        text_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        
        scrollbar = ttk.Scrollbar(text_frame)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        self.results_text = tk.Text(
            text_frame,
            wrap=tk.WORD,
            yscrollcommand=scrollbar.set,
            font=("Courier", 9),
            bg="white"
        )
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.config(command=self.results_text.yview)

        # Simple AI chatbot area
        chat_frame = ttk.LabelFrame(results_frame, text="Ask the AI about this result", padding="5")
        chat_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        chat_frame.columnconfigure(0, weight=1)
        chat_frame.rowconfigure(0, weight=1)

        self.chat_history = tk.Text(
            chat_frame,
            wrap=tk.WORD,
            height=6,
            state=tk.DISABLED,
            font=("Arial", 9),
        )
        self.chat_history.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 5))

        self.chat_entry = ttk.Entry(chat_frame)
        self.chat_entry.grid(row=1, column=0, sticky=(tk.W, tk.E), padx=(0, 5))
        self.chat_entry.bind("<Return>", lambda event: self.handle_chat_send())

        send_button = ttk.Button(chat_frame, text="Send", command=self.handle_chat_send)
        send_button.grid(row=1, column=1, sticky=tk.E)
        
        # Status bar
        status_frame = ttk.Frame(main_frame)
        status_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.status_label = ttk.Label(
            status_frame,
            text="Ready",
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        self.status_label.pack(fill=tk.X)
    
    def update_status(self, message):
        """Update status bar."""
        self.status_label.config(text=message)
        self.root.update_idletasks()
    
    def log_result(self, message):
        """Add message to results text."""
        self.results_text.insert(tk.END, message + "\n")
        self.results_text.see(tk.END)
        self.root.update_idletasks()

    # ------------------------
    # Visualization helpers
    # ------------------------
    def _code_to_image_array(self, code: np.ndarray) -> np.ndarray:
        """Convert 1D code vector into square 2D image array in [0, 1]."""
        if code is None:
            return None
        code = code.astype(np.float32)
        length = code.shape[0]
        side = int(np.ceil(np.sqrt(length)))
        padded = np.zeros(side * side, dtype=np.float32)
        padded[:length] = code
        img = padded.reshape(side, side)
        return img

    def _update_hash_canvas(self):
        """Render current hash1 as an image on the hash canvas."""
        if self.hash1 is None:
            return
        img_arr = self._code_to_image_array(self.hash1)
        if img_arr is None:
            return
        # Scale to 0-255 grayscale
        img_uint8 = (img_arr * 255).astype(np.uint8)
        img = Image.fromarray(img_uint8, mode="L")
        img = img.resize((200, 200), Image.Resampling.NEAREST)
        self.hash_photo = ImageTk.PhotoImage(img)
        self.hash_canvas.delete("all")
        self.hash_canvas.create_image(100, 100, image=self.hash_photo, anchor=tk.CENTER)

    def _update_encrypted_canvas(self):
        """Render current encrypted_hash1 as an image on the encrypted canvas."""
        if not self.encrypted_hash1 or 'encrypted' not in self.encrypted_hash1:
            return
        enc_vec = self.encrypted_hash1['encrypted']
        img_arr = self._code_to_image_array(enc_vec)
        if img_arr is None:
            return
        img_uint8 = (img_arr * 255).astype(np.uint8)
        img = Image.fromarray(img_uint8, mode="L")
        img = img.resize((200, 200), Image.Resampling.NEAREST)
        self.encrypted_photo = ImageTk.PhotoImage(img)
        self.encrypted_canvas.delete("all")
        self.encrypted_canvas.create_image(100, 100, image=self.encrypted_photo, anchor=tk.CENTER)
    
    def clear_results(self):
        """Clear results text."""
        self.results_text.delete(1.0, tk.END)
    
    def load_model(self):
        """Load trained model from checkpoint."""
        file_path = filedialog.askopenfilename(
            title="Select Model Checkpoint",
            filetypes=[
                ("PyTorch Model", "*.pth"),
                ("All Files", "*.*")
            ],
            initialdir="models"
        )
        
        if not file_path:
            return
        
        try:
            self.update_status("Loading model...")
            self.clear_results()
            self.log_result("=" * 70)
            self.log_result("MODEL LOADING")
            self.log_result("=" * 70)
            self.log_result(f"Loading model from: {file_path}")
            
            # Load checkpoint
            checkpoint = torch.load(file_path, map_location=self.device)
            
            # Get model parameters from checkpoint
            if 'train_config' in checkpoint:
                self.num_classes = checkpoint.get('num_classes', 100)
            else:
                # Try to infer from model state dict
                self.num_classes = 100  # Default
            
            # Create model
            self.model = DFHModel(
                input_size=(128, 128),
                num_classes=self.num_classes,
                hash_bits=self.hash_bits,
                dropout=0.5
            ).to(self.device)
            
            # Load state dict
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.eval()
            
            self.model_path = file_path
            self.model_status_label.config(
                text=f"✓ Model loaded\n{os.path.basename(file_path)}",
                foreground="green"
            )
            
            self.log_result(f"✓ Model loaded successfully!")
            self.log_result(f"  Device: {self.device}")
            self.log_result(f"  Number of classes: {self.num_classes}")
            self.log_result(f"  Hash bits: {self.hash_bits}")
            
            if 'best_val_acc' in checkpoint:
                self.log_result(f"  Best validation accuracy: {checkpoint['best_val_acc']:.2f}%")
            
            self.update_status("Model loaded successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{str(e)}")
            self.update_status("Model loading failed")
            self.log_result(f"✗ Error: {str(e)}")
    
    def select_image(self, image_num):
        """Select image file."""
        file_path = filedialog.askopenfilename(
            title=f"Select Image {image_num}",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("All Files", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        try:
            if image_num == 1:
                self.image1_path = file_path
                self.image1_label.config(
                    text=f"✓ {os.path.basename(file_path)}",
                    foreground="green"
                )
                self.display_image(file_path, self.image1_canvas)
            else:
                self.image2_path = file_path
                self.image2_label.config(
                    text=f"✓ {os.path.basename(file_path)}",
                    foreground="green"
                )
                self.display_image(file_path, self.image2_canvas)
            
            self.update_status(f"Image {image_num} selected")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image:\n{str(e)}")
    
    def display_image(self, image_path, canvas):
        """Display image on canvas."""
        try:
            # Load and resize image
            img = Image.open(image_path)
            img = img.convert('RGB')
            img.thumbnail((200, 200), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(img)
            
            # Clear canvas and display
            canvas.delete("all")
            canvas.create_image(100, 100, image=photo, anchor=tk.CENTER)
            canvas.image = photo  # Keep a reference
            
        except Exception as e:
            self.log_result(f"Error displaying image: {str(e)}")
    
    def preprocess_image(self, image_path):
        """Preprocess image for model input."""
        # Read image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Resize to 128x128
        img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Convert to tensor: (1, 1, 128, 128)
        img_tensor = torch.FloatTensor(img).unsqueeze(0).unsqueeze(0)
        
        return img_tensor
    
    def generate_hashes(self):
        """Generate hash codes for selected images."""
        if self.model is None:
            messagebox.showwarning("Warning", "Please load a model first!")
            return
        
        if self.image1_path is None:
            messagebox.showwarning("Warning", "Please select Image 1 first!")
            return
        
        try:
            self.update_status("Generating hash codes...")
            self.clear_results()
            self.log_result("=" * 70)
            self.log_result("HASH GENERATION")
            self.log_result("=" * 70)
            
            # Process Image 1
            self.log_result(f"\nProcessing Image 1: {os.path.basename(self.image1_path)}")
            img1_tensor = self.preprocess_image(self.image1_path).to(self.device)
            
            with torch.no_grad():
                _, _, hash1 = self.model(img1_tensor, return_hash=True)
                self.hash1 = hash1.cpu().numpy()[0]  # Convert to numpy array
            
            self.log_result(f"✓ Hash 1 generated: {len(self.hash1)} bits")
            self.log_result(f"  Hash 1 (first 32 bits): {''.join(map(str, self.hash1[:32].astype(int)))}")
            self.log_result(f"  Hash 1 (last 32 bits): {''.join(map(str, self.hash1[-32:].astype(int)))}")
            
            # Process Image 2 if available
            if self.image2_path:
                self.log_result(f"\nProcessing Image 2: {os.path.basename(self.image2_path)}")
                img2_tensor = self.preprocess_image(self.image2_path).to(self.device)
                
                with torch.no_grad():
                    _, _, hash2 = self.model(img2_tensor, return_hash=True)
                    self.hash2 = hash2.cpu().numpy()[0]
                
                self.log_result(f"✓ Hash 2 generated: {len(self.hash2)} bits")
                self.log_result(f"  Hash 2 (first 32 bits): {''.join(map(str, self.hash2[:32].astype(int)))}")
                self.log_result(f"  Hash 2 (last 32 bits): {''.join(map(str, self.hash2[-32:].astype(int)))}")
                
                # Compute Hamming distance
                hamming_dist = np.sum(self.hash1 != self.hash2)
                normalized_dist = hamming_dist / len(self.hash1)
                
                self.log_result(f"\nHamming Distance: {hamming_dist}/{len(self.hash1)} ({normalized_dist:.4f})")
            
            # Update visualization for hash code of Image 1
            self._update_hash_canvas()

            self.hash_status_label.config(
                text=f"✓ Hashes generated\n{len(self.hash1)} bits each",
                foreground="green"
            )

            # Show high-level hash equation used by the DFH model
            self.log_result("\nHash Code Equation (conceptual):")
            self.log_result("  x  = preprocessed image (grayscale, 128×128)")
            self.log_result("  f  = CNN_features(x)")
            self.log_result("  h_c = tanh(W · f + b)          # continuous hash")
            self.log_result("  h_b = sign(h_c) ∈ {0,1}^L      # binary hash code shown as the Hash image")
            
            self.update_status("Hash codes generated successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate hashes:\n{str(e)}")
            self.update_status("Hash generation failed")
            self.log_result(f"✗ Error: {str(e)}")
    
    def encrypt_hashes(self):
        """Encrypt hash codes."""
        if self.hash1 is None:
            messagebox.showwarning("Warning", "Please generate hash codes first!")
            return
        
        if not CRYPTO_AVAILABLE:
            messagebox.showwarning("Warning", "pycryptodome not available. Cannot encrypt.")
            return
        
        try:
            self.update_status("Encrypting hash codes...")
            self.log_result("\n" + "=" * 70)
            self.log_result("ENCRYPTION")
            self.log_result("=" * 70)
            
            # Generate secret key if not exists
            if self.secret_key is None:
                self.secret_key = generate_secret_key(self.hash_bits)
                self.log_result(f"✓ Secret key generated: {len(self.secret_key)} bits")
            
            # Encrypt hash 1
            encrypted1 = xor_encrypt(self.hash1.astype(np.uint8), self.secret_key)
            sha3_hash1 = sha3_hash(encrypted1)
            
            self.encrypted_hash1 = {
                'encrypted': encrypted1,
                'sha3': sha3_hash1
            }
            
            self.log_result(f"\n✓ Hash 1 encrypted")
            self.log_result(f"  Encrypted (first 32 bits): {''.join(map(str, encrypted1[:32]))}")
            self.log_result(f"  SHA3-512: {sha3_hash1[:64]}...")

            # Show encryption equations
            self.log_result("\nEncryption Equations:")
            self.log_result("  Given binary hash h_b and secret key k (same length):")
            self.log_result("    c = h_b ⊕ k                 # XOR encryption (bitwise)")
            self.log_result("    T = SHA3_512(c)             # final stored encrypted template (hex string)")

            # Update encrypted code visualization for Image 1
            self._update_encrypted_canvas()
            
            # Encrypt hash 2 if available
            if self.hash2 is not None:
                encrypted2 = xor_encrypt(self.hash2.astype(np.uint8), self.secret_key)
                sha3_hash2 = sha3_hash(encrypted2)
                
                self.encrypted_hash2 = {
                    'encrypted': encrypted2,
                    'sha3': sha3_hash2
                }
                
                self.log_result(f"\n✓ Hash 2 encrypted")
                self.log_result(f"  Encrypted (first 32 bits): {''.join(map(str, encrypted2[:32]))}")
                self.log_result(f"  SHA3-512: {sha3_hash2[:64]}...")
            
            self.encrypt_status_label.config(
                text="✓ Encrypted",
                foreground="green"
            )
            
            self.update_status("Encryption completed!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to encrypt:\n{str(e)}")
            self.update_status("Encryption failed")
            self.log_result(f"✗ Error: {str(e)}")
    
    def verify_match(self):
        """Verify if two images match."""
        if self.hash1 is None or self.hash2 is None:
            messagebox.showwarning("Warning", "Please generate hash codes for both images first!")
            return
        
        try:
            self.update_status("Verifying match...")
            self.log_result("\n" + "=" * 70)
            self.log_result("VERIFICATION")
            self.log_result("=" * 70)
            
            # Compute Hamming distance
            hamming_dist = np.sum(self.hash1 != self.hash2)
            normalized_dist = hamming_dist / len(self.hash1)
            
            # Threshold for matching (typically 0.1-0.2 for normalized distance)
            threshold = 0.15
            is_match = normalized_dist <= threshold
            
            self.log_result(f"\nHamming Distance: {hamming_dist}/{len(self.hash1)}")
            self.log_result(f"Normalized Distance: {normalized_dist:.4f}")
            self.log_result(f"Threshold: {threshold:.4f}")

            # Show verification equation
            self.log_result("\nVerification Equation:")
            self.log_result("  For two binary hashes h¹_b and h²_b of length L:")
            self.log_result("    d_H = (1 / L) · Σ |h¹_b[i] − h²_b[i]|   # normalized Hamming distance")
            self.log_result("    MATCH if d_H ≤ threshold, otherwise NO MATCH")
            self.log_result(f"\n{'=' * 70}")
            
            if is_match:
                self.log_result("✓ MATCH: Images belong to the same person")
                self.verify_result_label.config(
                    text="✓ MATCH",
                    foreground="green"
                )
            else:
                self.log_result("✗ NO MATCH: Images belong to different persons")
                self.verify_result_label.config(
                    text="✗ NO MATCH",
                    foreground="red"
                )
            
            self.log_result(f"{'=' * 70}")
            
            # Additional statistics
            self.log_result(f"\nStatistics:")
            self.log_result(f"  Hash 1 - Ones: {np.sum(self.hash1 == 1)}, Zeros: {np.sum(self.hash1 == 0)}")
            self.log_result(f"  Hash 2 - Ones: {np.sum(self.hash2 == 1)}, Zeros: {np.sum(self.hash2 == 0)}")
            self.log_result(f"  Matching bits: {np.sum(self.hash1 == self.hash2)}/{len(self.hash1)}")
            
            self.update_status("Verification completed!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to verify:\n{str(e)}")
            self.update_status("Verification failed")
            self.log_result(f"✗ Error: {str(e)}")

    # ------------------------
    # Simple AI chatbot
    # ------------------------
    def handle_chat_send(self):
        """Handle user sending a chat question."""
        question = self.chat_entry.get().strip()
        if not question:
            return

        # Show user message
        self._append_chat("You", question)
        self.chat_entry.delete(0, tk.END)

        # Generate response
        answer = self._answer_user_question(question)
        self._append_chat("AI", answer)

    def _append_chat(self, speaker: str, text: str):
        """Append a message to the chat history."""
        self.chat_history.config(state=tk.NORMAL)
        self.chat_history.insert(tk.END, f"{speaker}: {text}\n")
        self.chat_history.see(tk.END)
        self.chat_history.config(state=tk.DISABLED)

    def _answer_user_question(self, question: str) -> str:
        """
        Very simple rule-based 'AI' to explain how the conclusion was reached.
        This runs locally (no internet/API needed) and focuses on explaining
        the DFH pipeline, hash codes, encryption, and verification.
        """
        q = question.lower()

        if "how" in q and ("encrypt" in q or "encryption" in q):
            return (
                "The system first converts your face image into a binary hash code using the DFH CNN. "
                "Then it XORs that binary code with a random secret key (same length), which scrambles "
                "the bits. Finally, it runs SHA3‑512 on the XOR result to produce a fixed‑length, "
                "irreversible encrypted template that is stored or compared."
            )

        if "hash" in q or "code" in q:
            return (
                "The hash code is a compact binary representation of your face produced by the DFH model. "
                "Each bit is like a yes/no feature learned during training. Similar faces produce similar "
                "hash codes (small Hamming distance), while different faces produce very different codes."
            )

        if "distance" in q or "hamming" in q or "match" in q:
            return (
                "To decide if two images belong to the same person, we compare their hash codes bit‑by‑bit. "
                "The Hamming distance counts how many bits are different. If the normalized distance is "
                "below a threshold (e.g., 0.15), the system reports a MATCH; otherwise it reports NO MATCH."
            )

        if "pipeline" in q or "steps" in q or "how it works" in q:
            return (
                "The pipeline is: (1) preprocess the face image (grayscale, resize, normalize), "
                "(2) pass it through the DFH CNN to get a continuous feature vector, "
                "(3) apply tanh + thresholding to obtain a binary hash code, "
                "(4) XOR that code with a secret key, and (5) hash the result with SHA3‑512. "
                "Verification compares hash codes (or their encrypted forms) using Hamming distance."
            )

        if "security" in q or "safe" in q or "privacy" in q:
            return (
                "Security comes from two layers: (1) the binary hash code is not a direct image, "
                "so you can't reconstruct the face easily from the code, and (2) the code is further "
                "encrypted with XOR + SHA3‑512. Even if someone steals the stored hash string, they "
                "cannot reverse it to obtain your face or the original binary code."
            )

        # Default generic explanation
        return (
            "This interface takes your uploaded face image, runs it through the trained DFH network "
            "to get a binary hash code (shown as the Hash image), then encrypts that code to produce "
            "the Encrypted image. The decision (match / no match) is based on the Hamming distance "
            "between hash codes. You can ask about 'hash', 'encryption', 'Hamming distance', or "
            "'pipeline steps' for more detailed explanations."
        )


def main():
    """Main entry point."""
    root = tk.Tk()
    app = BiometricEncryptionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

