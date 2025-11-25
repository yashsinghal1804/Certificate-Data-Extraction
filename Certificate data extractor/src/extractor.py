"""
Semantic extraction module using LLM or regex fallback.
Phase 4: Semantic Extraction (The "Brain")

This module takes the messy raw text and converts it to JSON using LLM-based extraction.
"""

import google.generativeai as genai
import json
import os
from dotenv import load_dotenv

from .schemas import CertificateData

# Load environment variables
load_dotenv()

# Note: API key will be loaded at runtime in the function to ensure it's available


def extract_certificate_data(raw_text: str) -> CertificateData:
    """
    Extract structured certificate data from raw OCR text using LLM.
    
    This function uses Google Gemini API to parse unstructured certificate text
    and extract structured data matching the CertificateData schema.
    
    Args:
        raw_text: Raw text string extracted from OCR
        
    Returns:
        CertificateData object with validated extracted information
        
    Raises:
        ValueError: If API key is missing or extraction fails
        RuntimeError: If JSON parsing or validation fails
    """
    # Load API key at runtime to ensure it's available
    api_key = os.getenv("GOOGLE_API_KEY")
    
    # Check if API key is available
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found in environment variables. "
            "Please set GOOGLE_API_KEY in your .env file or environment."
        )
    
    # Configure genai with the API key
    genai.configure(api_key=api_key)
    
    # Handle empty text
    if not raw_text or not raw_text.strip():
        return CertificateData(
            recipient_name="",
            issuing_organization="",
            certificate_title="",
            issue_date="",
            confidence_score=0.0
        )
    
    # Construct a prompt that strictly asks for JSON output matching CertificateData fields
    # Crucial: The prompt must enforce that the output is pure JSON without Markdown formatting
    prompt = f"""You are a precise data extraction engine. Extract certificate data from the following raw OCR text.

Extract the following fields:
- recipient_name: The person receiving the certificate
- issuing_organization: The university or company issuing the certificate
- certificate_title: Title of the certificate (e.g., "Master of Science", "Employee of the Month")
- issue_date: Issue date normalized to YYYY-MM-DD if possible, or raw string
- certificate_id: Unique credential ID if available (can be null)
- confidence_score: Your confidence in the extraction (0.0 to 1.0)

IMPORTANT: Return ONLY valid JSON. Do NOT use Markdown code blocks (no ```json or ```). 
Return pure JSON only, starting with {{ and ending with }}.

Raw OCR text:
{raw_text}

Return the JSON:"""
    
    def _generate_with_model(model_name: str):
        """Helper to initialize model and generate content."""
        model = genai.GenerativeModel(model_name)
        return model.generate_content(prompt)

    primary_model_name = "models/gemini-flash-latest"
    fallback_model_name = "models/gemini-3-pro-preview"
    response = None
    used_model = None
    
    # Try primary model first, fall back if initialization OR generation fails
    for model_name in (primary_model_name, fallback_model_name):
        try:
            response = _generate_with_model(model_name)
            used_model = model_name
            if model_name == fallback_model_name:
                print(f"⚠ Using fallback model '{fallback_model_name}' due to primary model unavailability.")
            break
        except Exception as model_error:
            print(
                f"⚠ Warning: Model '{model_name}' unavailable ({model_error}). "
                f"{'Trying fallback...' if model_name == primary_model_name else 'No more fallbacks available.'}"
            )
            if model_name == fallback_model_name:
                raise RuntimeError(
                    "Certificate data extraction failed: "
                    f"Both primary ({primary_model_name}) and fallback ({fallback_model_name}) models are unavailable. "
                    f"Original error: {model_error}"
                ) from model_error
    
    if response is None:
        raise RuntimeError("Certificate data extraction failed: no model response received.")
    
    try:
        result_text = response.text.strip()
        
        # Remove any Markdown formatting that might have been added despite instructions
        # This is a safety measure to ensure we get pure JSON
        result_text = result_text.strip()
        if result_text.startswith("```json"):
            result_text = result_text[7:].strip()
        elif result_text.startswith("```"):
            result_text = result_text[3:].strip()
        if result_text.endswith("```"):
            result_text = result_text[:-3].strip()
        
        # Parse the LLM response string into a dictionary
        data = json.loads(result_text)
        
        # Pass that dictionary into CertificateData(**data) to validate it
        certificate_data = CertificateData(**data)
        
        # Return the validated CertificateData object
        return certificate_data
        
    except json.JSONDecodeError as e:
        # Safely handle case where result_text might not be defined
        result_preview = result_text[:200] if 'result_text' in locals() else "N/A"
        raise RuntimeError(
            f"Failed to parse LLM response as JSON: {e}. "
            f"Response text: {result_preview}..."
        ) from e
    except Exception as e:
        raise RuntimeError(
            f"Certificate data extraction failed: {e}. "
            f"This could be due to API error, network issue, or invalid response format."
        ) from e

