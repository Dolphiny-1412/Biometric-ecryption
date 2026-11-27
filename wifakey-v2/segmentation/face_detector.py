"""
Face Detection and Segmentation Module
Uses Haar Cascade classifier for robust face detection.
Inspired by classical face detection approaches.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional


class FaceDetector:
    """
    Face detection using Haar Cascade classifier.
    Detects faces in images and extracts face regions for further processing.
    """
    
    def __init__(self, cascade_path: Optional[str] = None):
        """
        Initialize face detector.
        
        Args:
            cascade_path: Path to Haar Cascade XML file.
                         If None, uses default OpenCV frontal face cascade.
        """
        if cascade_path is None:
            # Use OpenCV's default frontal face cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise ValueError(f"Could not load cascade from {cascade_path}")
    
    def detect_faces(self, image: np.ndarray, scale_factor: float = 1.1,
                    min_neighbors: int = 5, min_size: Tuple[int, int] = (30, 30)) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input grayscale image
            scale_factor: Parameter specifying how much the image size is reduced
                         at each image scale (typically 1.1-1.3)
            min_neighbors: Minimum number of neighbors each candidate rectangle
                          should have to retain it (higher = fewer false positives)
            min_size: Minimum possible face size (width, height)
            
        Returns:
            List of detected faces as (x, y, width, height) tuples
        """
        faces = self.face_cascade.detectMultiScale(
            image,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces.tolist() if len(faces) > 0 else []
    
    def extract_face(self, image: np.ndarray, face_rect: Tuple[int, int, int, int],
                    target_size: Optional[Tuple[int, int]] = None,
                    padding: int = 0) -> np.ndarray:
        """
        Extract face region from image.
        
        Args:
            image: Input image
            face_rect: Face rectangle (x, y, width, height)
            target_size: Optional target size for resizing (width, height)
            padding: Additional padding around face region
            
        Returns:
            Extracted face image
        """
        x, y, w, h = face_rect
        
        # Add padding
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = w + 2 * padding
        h = h + 2 * padding
        
        # Ensure coordinates are within image bounds
        h_img, w_img = image.shape[:2]
        x = max(0, min(x, w_img))
        y = max(0, min(y, h_img))
        w = min(w, w_img - x)
        h = min(h, h_img - y)
        
        # Extract face region
        face = image[y:y+h, x:x+w]
        
        # Resize if target size specified
        if target_size:
            face = cv2.resize(face, target_size, interpolation=cv2.INTER_AREA)
        
        return face
    
    def detect_and_extract(self, image: np.ndarray, target_size: Optional[Tuple[int, int]] = None,
                          return_all: bool = False) -> Optional[np.ndarray]:
        """
        Detect and extract the largest face from image.
        
        Args:
            image: Input image (can be color or grayscale)
            target_size: Optional target size for extracted face
            return_all: If True, return all detected faces; if False, return largest only
            
        Returns:
            Extracted face(s) as numpy array(s), or None if no face detected
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Detect faces
        faces = self.detect_faces(gray)
        
        if len(faces) == 0:
            return None
        
        if return_all:
            # Return all detected faces
            extracted_faces = []
            for face_rect in faces:
                face = self.extract_face(image, face_rect, target_size)
                extracted_faces.append(face)
            return extracted_faces
        else:
            # Return the largest face (by area)
            largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
            return self.extract_face(image, largest_face, target_size)
    
    def draw_faces(self, image: np.ndarray, faces: List[Tuple[int, int, int, int]],
                  color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
        """
        Draw rectangles around detected faces.
        
        Args:
            image: Input image
            faces: List of face rectangles (x, y, width, height)
            color: Rectangle color (B, G, R)
            thickness: Rectangle line thickness
            
        Returns:
            Image with drawn rectangles
        """
        result = image.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(result, (x, y), (x + w, y + h), color, thickness)
        return result


