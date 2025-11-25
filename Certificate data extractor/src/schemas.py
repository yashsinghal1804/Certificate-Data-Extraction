"""
Pydantic models for certificate data validation.

Phase 1: Data Schema (Pydantic)
This module defines the strict output schema to ensure downstream usability.
"""

from typing import Optional
from pydantic import BaseModel, Field, field_validator, ConfigDict


class CertificateData(BaseModel):
    """
    Strict output schema for certificate data extraction.
    
    This model ensures all extracted certificate data conforms to a consistent
    structure, making it suitable for downstream processing, storage, and analysis.
    """
    
    recipient_name: str = Field(
        ...,
        description="The person receiving the certificate",
        min_length=1,
        examples=["John Doe", "Jane Smith"]
    )
    
    issuing_organization: str = Field(
        ...,
        description="The university or company issuing the certificate",
        min_length=1,
        examples=["University of Technology", "Acme Corporation"]
    )
    
    certificate_title: str = Field(
        ...,
        description="Title of the certificate (e.g., 'Master of Science', 'Employee of the Month')",
        min_length=1,
        examples=["Master of Science", "Employee of the Month", "Certificate of Completion"]
    )
    
    issue_date: str = Field(
        ...,
        description="Issue date normalized to YYYY-MM-DD if possible, or raw string",
        min_length=1,
        examples=["2024-06-15", "June 15, 2024", "15/06/2024"]
    )
    
    certificate_id: Optional[str] = Field(
        None,
        description="Unique credential ID if available",
        examples=["CERT-2024-001", "12345", None]
    )
    
    confidence_score: float = Field(
        ...,
        description="Estimate of extraction success (0.0 to 1.0)",
        ge=0.0,
        le=1.0,
        examples=[0.95, 0.75, 0.50]
    )
    
    @field_validator('recipient_name', 'issuing_organization', 'certificate_title', 'issue_date')
    @classmethod
    def validate_non_empty_string(cls, v: str) -> str:
        """Ensure required string fields are not empty after stripping."""
        if not v or not v.strip():
            raise ValueError("Field cannot be empty")
        return v.strip()
    
    @field_validator('certificate_id')
    @classmethod
    def validate_certificate_id(cls, v: Optional[str]) -> Optional[str]:
        """Validate certificate ID if provided."""
        if v is not None:
            v = v.strip()
            if not v:
                return None
        return v
    
    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "recipient_name": "John Doe",
                "issuing_organization": "University of Technology",
                "certificate_title": "Master of Science in Computer Science",
                "issue_date": "2024-06-15",
                "certificate_id": "CERT-2024-001",
                "confidence_score": 0.95
            }
        }
    )


