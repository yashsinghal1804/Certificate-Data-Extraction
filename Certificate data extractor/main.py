"""
Main CLI entry point for certificate data extraction.
"""

import os
import json
import sys
from pathlib import Path
from dotenv import load_dotenv

os.environ["GOOGLE_API_KEY"] ="AIzaSyBG2wn9v-vPSKPBpY2nw7pmOQb5BwuMU4"

from src.preprocessor import preprocess_image
from src.ocr_engine import OCREngine
from src.extractor import extract_certificate_data
from src.schemas import CertificateData


def main():
    """Main execution pipeline."""
    # Load environment variables
    load_dotenv()
    
    # Define paths
    input_dir = Path("data/input")
    output_dir = Path("data/output")
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if input directory exists
    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        print(f"Please create it and add certificate images (JPG, PNG) to process.")
        sys.exit(1)
    
    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = [
        f for f in input_dir.iterdir()
        if f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No image files found in '{input_dir}'.")
        print(f"Supported formats: {', '.join(image_extensions)}")
        sys.exit(1)
    
    print(f"Found {len(image_files)} image(s) to process.\n")
    
    # Initialize OCR engine
    print("Initializing OCR engine...")
    try:
        ocr_engine = OCREngine(languages=['en'])  # Auto-detects GPU
        print(f"OCR engine initialized (GPU: {ocr_engine.gpu})\n")
    except Exception as e:
        print(f"Error initializing OCR engine: {e}")
        sys.exit(1)
    
    # Check for API key
    print("Checking for Google Gemini API key...")
    if os.getenv("GOOGLE_API_KEY"):
        print("Using Google Gemini API for extraction\n")
    else:
        print("⚠ Warning: GOOGLE_API_KEY not found. Extraction will fail without API key.\n")
    
    # Process each image
    successful = 0
    failed = 0
    
    for image_file in image_files:
        print(f"Processing: {image_file.name}")
        
        try:
            # Step 1: Preprocess image
            processed_image = preprocess_image(image_file)
            print("  ✓ Image preprocessed")
            
            # Step 2: Extract raw text with OCR
            raw_text = ocr_engine.extract_text(processed_image)
            if not raw_text.strip():
                print("  ⚠ Warning: No text detected in image")
            else:
                print(f"  ✓ Text extracted ({len(raw_text)} characters)")
            
            # Step 3: Parse with LLM
            structured_data = extract_certificate_data(raw_text)
            print(f"  ✓ Data extracted (confidence: {structured_data.confidence_score:.2f})")
            
            # Step 4: Save to JSON
            output_file = output_dir / f"{image_file.stem}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(structured_data.model_dump(), f, indent=2, ensure_ascii=False)
            
            print(f"  ✓ Saved to: {output_file}")
            print()
            successful += 1
            
        except FileNotFoundError as e:
            print(f"  ✗ Error: {e}\n")
            failed += 1
        except ValueError as e:
            print(f"  ✗ Error: {e}\n")
            failed += 1
        except Exception as e:
            print(f"  ✗ Unexpected error: {e}\n")
            failed += 1
    
    # Summary
    print("=" * 50)
    print(f"Processing complete!")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(image_files)}")
    print("=" * 50)


if __name__ == "__main__":
    main()

