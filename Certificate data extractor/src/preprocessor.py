"""
Image pre-processing module for certificate images.
Phase 2: Image Pre-processing

Certificates often have backgrounds that confuse OCR. This module handles:
- Noise reduction
- Binarization (high-contrast thresholding crucial for cursive fonts)
- Optional perspective correction
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Union, Optional


def preprocess_image(
    image_path: Union[str, Path],
    enhance_contrast: bool = True,
    denoise: bool = True
) -> np.ndarray:
    """
    Preprocess a certificate image to improve OCR accuracy.
    
    This function is optimized for certificates with decorative fonts (Script, Calligraphy)
    and non-standard layouts. It uses adaptive thresholding to create high-contrast
    images that are easier for OCR engines to process.
    
    Args:
        image_path: Path to the input image file
        enhance_contrast: Whether to apply contrast enhancement (default: True)
        denoise: Whether to apply minimal denoising (default: True)
        
    Returns:
        Preprocessed image as numpy array (grayscale, thresholded)
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image cannot be loaded or is invalid
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Load image
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not load image from: {image_path}. Unsupported format or corrupted file.")
    
    if img.size == 0:
        raise ValueError(f"Image is empty: {image_path}")
    
    # Convert to grayscale
    # This is the first step as specified in the spec
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Optional: Enhance contrast before thresholding
    # This helps with cursive fonts that may have lower contrast
    if enhance_contrast:
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # This improves local contrast without over-amplifying noise
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    
    # Adaptive Thresholding: Separate text from background patterns/watermarks
    # This is crucial for certificates with decorative backgrounds
    # Using ADAPTIVE_THRESH_GAUSSIAN_C for better handling of varying lighting
    # Optimized parameters for cursive/decorative fonts:
    # - Larger blockSize helps with varying background
    # - Smaller C value preserves thin strokes in cursive fonts
    thresholded = cv2.adaptiveThreshold(
        gray,
        255,  # Maximum value assigned to pixels
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # Gaussian-weighted sum of neighborhood
        cv2.THRESH_BINARY,  # Binary thresholding
        11,  # blockSize: size of neighborhood for calculating threshold (must be odd)
        2    # C: constant subtracted from mean (lower = more sensitive, preserves thin strokes)
    )
    
    # Denoise: Minimal noise removal to keep font edges sharp
    # This is important for preserving the fine details of cursive fonts
    if denoise:
        # Using fastNlMeansDenoising for better preservation of text details
        # Lower h value = less denoising = sharper edges (important for cursive)
        denoised = cv2.fastNlMeansDenoising(
            thresholded,
            None,
            h=10,  # Filter strength (lower = less aggressive)
            templateWindowSize=7,  # Size of template patch
            searchWindowSize=21    # Size of search window
        )
    else:
        denoised = thresholded
    
    return denoised


