"""
OCR Engine module using EasyOCR for text extraction.

Phase 3: The OCR Engine
This module provides a robust wrapper around the easyocr library to extract text
from processed certificate images.
"""

import easyocr
import numpy as np
from typing import List
import torch


class OCREngine:
    """
    Robust wrapper around EasyOCR for extracting text from processed images.
    
    This class handles OCR initialization with GPU support and provides
    a simple interface for text extraction from numpy array images.
    """
    
    def __init__(self, languages: List[str] = ['en']):
        """
        Initialize the OCR engine with EasyOCR Reader.
        
        Args:
            languages: List of language codes to use (default: ['en'])
                      Examples: ['en'], ['en', 'fr'], ['en', 'es', 'de']
        
        Note:
            GPU availability is automatically detected using torch.cuda.is_available()
        """
        self.languages = languages
        
        # Check if GPU is available
        # If torch.cuda.is_available() is True, set gpu=True, otherwise False
        self.gpu = torch.cuda.is_available()
        
        # Initialize the EasyOCR Reader
        try:
            self.reader = easyocr.Reader(
                self.languages,
                gpu=self.gpu,
                verbose=False
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize EasyOCR reader: {e}. "
                f"Make sure EasyOCR is properly installed and models are downloaded."
            ) from e
    
    def extract_text(self, image_array: np.ndarray) -> str:
        """
        Extract text from a processed image numpy array.
        
        This method takes the numpy array from OpenCV preprocessing and uses
        EasyOCR to extract all text, returning it as a single concatenated string.
        
        Args:
            image_array: Preprocessed numpy array image from OpenCV
            
        Returns:
            Single string containing all detected text, joined by spaces.
            Returns empty string if no text is detected or if OCR fails.
            
        Raises:
            ValueError: If image_array is invalid or empty
            RuntimeError: If OCR processing fails
        """
        # Validate input
        if image_array is None:
            raise ValueError("Image array cannot be None")
        
        if image_array.size == 0:
            raise ValueError("Image array is empty")
        
        try:
            # Use reader.readtext with detail=0 to get just the text strings
            # detail=0 returns a list of strings instead of tuples
            text_list = self.reader.readtext(image_array, detail=0)
            
            # If no text detected, return empty string
            if not text_list:
                return ""
            
            # Join the list of strings into a single "blob" of text, separated by spaces
            text_blob = " ".join(text_list)
            
            return text_blob
            
        except Exception as e:
            # Error handling: catch any OCR failures
            raise RuntimeError(
                f"OCR extraction failed: {e}. "
                f"This could be due to image format issues, corrupted image, or OCR engine error."
            ) from e


