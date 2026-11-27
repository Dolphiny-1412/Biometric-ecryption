"""
Face-Like Encrypted Image Generation Module
Random Encoder-Decoder with Distortions
"""

import numpy as np
import torch
import torch.nn as nn
import cv2
from scipy.ndimage import gaussian_filter, map_coordinates


class RandomEncoder(nn.Module):
    """Randomly initialized encoder (not trained)."""
    
    def __init__(self, latent_dim=64, rng=None):
        super(RandomEncoder, self).__init__()
        self.rng = rng if rng is not None else np.random.default_rng()
        
        # Randomly initialize weights
        self.conv1 = nn.Conv2d(1, 32, 4, 2, 1)
        self.conv2 = nn.Conv2d(32, 64, 4, 2, 1)
        self.conv3 = nn.Conv2d(64, 128, 4, 2, 1)
        self.conv4 = nn.Conv2d(128, latent_dim, 4, 1, 0)
        
        # Random initialization using provided RNG
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Random weights from uniform distribution
                weight_data = torch.FloatTensor(m.weight.shape)
                weight_data.uniform_(-0.1, 0.1)
                m.weight.data = weight_data
                if m.bias is not None:
                    bias_data = torch.FloatTensor(m.bias.shape)
                    bias_data.uniform_(-0.1, 0.1)
                    m.bias.data = bias_data
    
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.tanh(self.conv4(x))
        return x


class RandomDecoder(nn.Module):
    """Randomly initialized decoder (not trained)."""
    
    def __init__(self, latent_dim=64, rng=None):
        super(RandomDecoder, self).__init__()
        self.rng = rng if rng is not None else np.random.default_rng()
        
        self.deconv1 = nn.ConvTranspose2d(latent_dim, 128, 4, 1, 0)
        self.deconv2 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.deconv3 = nn.ConvTranspose2d(64, 32, 4, 2, 1)
        self.deconv4 = nn.ConvTranspose2d(32, 1, 4, 2, 1)
        
        # Random initialization using provided RNG
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                weight_data = torch.FloatTensor(m.weight.shape)
                weight_data.uniform_(-0.1, 0.1)
                m.weight.data = weight_data
                if m.bias is not None:
                    bias_data = torch.FloatTensor(m.bias.shape)
                    bias_data.uniform_(-0.1, 0.1)
                    m.bias.data = bias_data
    
    def forward(self, z):
        z = torch.relu(self.deconv1(z))
        z = torch.relu(self.deconv2(z))
        z = torch.relu(self.deconv3(z))
        z = torch.sigmoid(self.deconv4(z))
        return z


def elastic_warp(image, sigma, alpha, rng):
    """
    Apply random elastic warping.
    
    Args:
        image: Input image (numpy array, shape (H, W))
        sigma: Standard deviation for Gaussian filter
        alpha: Scaling factor for displacement
        rng: Random number generator
    
    Returns:
        numpy.ndarray: Warped image
    """
    h, w = image.shape
    
    # Generate random displacement fields
    dx = gaussian_filter((rng.np_rng.random((h, w)) * 2 - 1), sigma, mode="constant") * alpha
    dy = gaussian_filter((rng.np_rng.random((h, w)) * 2 - 1), sigma, mode="constant") * alpha
    
    # Create coordinate grids
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
    
    # Apply warping
    warped = map_coordinates(image, indices, order=1, mode='reflect').reshape(h, w)
    
    return warped


def block_scramble(image, block_size, rng):
    """
    Apply random block scrambling.
    
    Args:
        image: Input image (numpy array, shape (H, W))
        block_size: Size of blocks
        rng: Random number generator
    
    Returns:
        numpy.ndarray: Scrambled image
    """
    h, w = image.shape
    
    # Calculate number of blocks
    num_blocks_h = h // block_size
    num_blocks_w = w // block_size
    
    # Create blocks
    blocks = []
    for i in range(num_blocks_h):
        for j in range(num_blocks_w):
            block = image[i*block_size:(i+1)*block_size, j*block_size:(j+1)*block_size]
            blocks.append(block)
    
    # Random permutation
    permutation = rng.random_permutation(len(blocks))
    
    # Reassemble
    scrambled = np.zeros_like(image)
    idx = 0
    for i in range(num_blocks_h):
        for j in range(num_blocks_w):
            scrambled[i*block_size:(i+1)*block_size, j*block_size:(j+1)*block_size] = blocks[permutation[idx]]
            idx += 1
    
    return scrambled


def pixel_dropout(image, dropout_rate, rng):
    """
    Apply random pixel dropout.
    
    Args:
        image: Input image (numpy array, shape (H, W))
        dropout_rate: Probability of dropping a pixel
        rng: Random number generator
    
    Returns:
        numpy.ndarray: Image with dropped pixels
    """
    mask = (rng.np_rng.random(image.shape) > dropout_rate).astype(np.float32)
    return image * mask


def add_adversarial_noise(image, epsilon, rng):
    """
    Add random adversarial noise.
    
    Args:
        image: Input image (numpy array, shape (H, W))
        epsilon: Noise magnitude
        rng: Random number generator
    
    Returns:
        numpy.ndarray: Noisy image
    """
    noise = rng.np_rng.normal(0, 1, image.shape) * epsilon
    noisy = np.clip(image + noise, 0, 1)
    return noisy


def generate_face_like_image(image, rng, device='cpu'):
    """
    Generate face-like encrypted image using random encoder-decoder and distortions.
    
    Args:
        image: Preprocessed image (numpy array, shape (H, W))
        rng: SecureRandomGenerator instance
        device: Device to run on
    
    Returns:
        numpy.ndarray: Face-like encrypted image, shape (H, W)
        dict: Generation parameters
    """
    # Random encoder-decoder parameters
    latent_dim = rng.random_int(32, 128)
    
    # Create random encoder-decoder
    encoder = RandomEncoder(latent_dim=latent_dim, rng=rng.np_rng)
    decoder = RandomDecoder(latent_dim=latent_dim, rng=rng.np_rng)
    
    encoder = encoder.to(device)
    decoder = decoder.to(device)
    encoder.eval()
    decoder.eval()
    
    # Convert image to tensor
    image_tensor = torch.FloatTensor(image).unsqueeze(0).unsqueeze(0).to(device)
    
    # Encode and decode
    with torch.no_grad():
        z = encoder(image_tensor)
        x_hat = decoder(z)
        x_hat = x_hat.squeeze().cpu().numpy()
    
    # Apply distortions
    # 1. Elastic warping
    sigma = rng.random_float(5, 15)
    alpha = rng.random_float(10, 50)
    x_hat = elastic_warp(x_hat, sigma, alpha, rng)
    
    # 2. Block scrambling
    block_size = rng.random_int(8, 32)
    x_hat = block_scramble(x_hat, block_size, rng)
    
    # 3. Pixel dropout
    dropout_rate = rng.random_float(0.1, 0.3)
    x_hat = pixel_dropout(x_hat, dropout_rate, rng)
    
    # 4. Adversarial noise
    epsilon = rng.random_float(0.05, 0.15)
    x_hat = add_adversarial_noise(x_hat, epsilon, rng)
    
    # Clip to [0, 1]
    x_hat = np.clip(x_hat, 0, 1)
    
    params = {
        'latent_dim': latent_dim,
        'elastic_sigma': float(sigma),
        'elastic_alpha': float(alpha),
        'block_size': block_size,
        'dropout_rate': float(dropout_rate),
        'noise_epsilon': float(epsilon)
    }
    
    return x_hat, params

