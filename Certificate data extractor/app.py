"""
Streamlit Web Application for Certificate Data Extraction.

This is the main entry point for the web application that provides:
- Image upload and certificate data extraction
- Database history viewing and export
"""

import os
import tempfile
import json
from pathlib import Path

import streamlit as st
import pandas as pd

# Set Google API key before importing extractor module
os.environ["GOOGLE_API_KEY"] = "AIzaSyBG2wn9v-vPSKPBpY2nw7pmOQb5BwuMU4o"

from src.preprocessor import preprocess_image
from src.ocr_engine import OCREngine
from src.extractor import extract_certificate_data
from src.schemas import CertificateData
from src.database import init_db, save_certificate, fetch_all_certificates


# Page configuration
st.set_page_config(
    page_title="Certificate Data Extractor",
    page_icon="📜",
    layout="wide"
)

# Initialize database on startup (non-blocking - app will start even if MongoDB is unavailable)
db_connected = init_db()
if not db_connected:
    st.warning("⚠️ MongoDB connection failed. Database operations will not work until MongoDB is running.")

# Initialize OCR engine (cached to avoid re-initialization)
@st.cache_resource
def get_ocr_engine():
    """Get or create OCR engine instance."""
    return OCREngine(languages=['en'])


def main():
    """Main application function."""
    
    # Sidebar navigation
    st.sidebar.title("📜 Certificate Extractor")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        ["Upload & Extract", "Database History"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "Upload certificate images to extract structured data using OCR and AI. "
        "View and export your extraction history from the database."
    )
    
    # Main content area
    if page == "Upload & Extract":
        render_upload_page()
    elif page == "Database History":
        render_history_page()


def render_upload_page():
    """Render the upload and extraction page."""
    st.title("📤 Upload & Extract Certificate Data")
    st.markdown("Upload a certificate image to extract structured data.")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a certificate image",
        type=['jpg', 'jpeg', 'png'],
        help="Supported formats: JPG, JPEG, PNG"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        st.subheader("📷 Uploaded Image")
        st.image(uploaded_file, use_container_width=True)
        
        # Extract button
        if st.button("🔍 Extract Data", type="primary", use_container_width=True):
            extract_and_display_data(uploaded_file)
    
    # Display extraction results if available in session state
    if 'extracted_data' in st.session_state:
        display_editable_form(st.session_state.extracted_data)


def extract_and_display_data(uploaded_file):
    """Extract data from uploaded image and display results."""
    
    with st.spinner("Processing image... This may take a moment."):
        try:
            # Save uploaded file to temporary location
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            try:
                # Step 1: Preprocess image
                st.info("🔄 Preprocessing image...")
                processed_image = preprocess_image(tmp_path)
                
                # Step 2: Extract text with OCR
                st.info("🔤 Extracting text with OCR...")
                ocr_engine = get_ocr_engine()
                raw_text = ocr_engine.extract_text(processed_image)
                
                if not raw_text.strip():
                    st.warning("⚠️ No text detected in the image. Please ensure the image contains readable text.")
                    return
                
                # Step 3: Extract structured data with LLM
                st.info("🤖 Extracting structured data with AI...")
                certificate_data = extract_certificate_data(raw_text)
                
                # Store in session state for editing
                st.session_state.extracted_data = certificate_data
                st.session_state.raw_text = raw_text
                
                # Display success message
                st.success("✅ Data extraction completed!")
                
                # Display extracted JSON
                st.subheader("📋 Extracted Data (JSON)")
                st.json(certificate_data.model_dump())
                
            finally:
                # Clean up temporary file
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                    
        except Exception as e:
            st.error(f"❌ Error during extraction: {str(e)}")
            st.exception(e)


def display_editable_form(certificate_data: CertificateData):
    """Display an editable form pre-filled with extracted data."""
    
    st.markdown("---")
    st.subheader("✏️ Review & Edit Extracted Data")
    st.markdown("Review the extracted data and make any necessary corrections before saving.")
    
    with st.form("certificate_form", clear_on_submit=False):
        col1, col2 = st.columns(2)
        
        with col1:
            recipient_name = st.text_input(
                "Recipient Name *",
                value=certificate_data.recipient_name,
                help="Name of the person receiving the certificate"
            )
            
            issuing_organization = st.text_input(
                "Issuing Organization *",
                value=certificate_data.issuing_organization,
                help="University or company issuing the certificate"
            )
            
            certificate_title = st.text_input(
                "Certificate Title *",
                value=certificate_data.certificate_title,
                help="Title of the certificate"
            )
        
        with col2:
            issue_date = st.text_input(
                "Issue Date *",
                value=certificate_data.issue_date,
                help="Date the certificate was issued (YYYY-MM-DD format preferred)"
            )
            
            certificate_id = st.text_input(
                "Certificate ID",
                value=certificate_data.certificate_id or "",
                help="Unique credential ID (optional)"
            )
            
            confidence_score = st.number_input(
                "Confidence Score",
                min_value=0.0,
                max_value=1.0,
                value=float(certificate_data.confidence_score),
                step=0.01,
                help="Extraction confidence (0.0 to 1.0)"
            )
        
        # Form submission button
        submitted = st.form_submit_button("💾 Save to Database", type="primary", use_container_width=True)
        
        if submitted:
            try:
                # Validate and create CertificateData object
                edited_data = CertificateData(
                    recipient_name=recipient_name.strip(),
                    issuing_organization=issuing_organization.strip(),
                    certificate_title=certificate_title.strip(),
                    issue_date=issue_date.strip(),
                    certificate_id=certificate_id.strip() if certificate_id.strip() else None,
                    confidence_score=confidence_score
                )
                
                # Save to database
                record_id = save_certificate(edited_data)
                
                st.success(f"✅ Certificate data saved successfully! (Record ID: {record_id})")
                
                # Clear session state
                if 'extracted_data' in st.session_state:
                    del st.session_state.extracted_data
                if 'raw_text' in st.session_state:
                    del st.session_state.raw_text
                
                # Rerun to clear form
                st.rerun()
                
            except ValueError as e:
                st.error(f"❌ Validation error: {str(e)}")
            except Exception as e:
                st.error(f"❌ Error saving to database: {str(e)}")
                st.exception(e)


def render_history_page():
    """Render the database history page."""
    st.title("📊 Database History")
    st.markdown("View and export all extracted certificate records.")
    
    try:
        # Fetch all certificates
        records = fetch_all_certificates()
        
        if not records:
            st.info("📭 No certificates in database yet. Upload and extract some certificates to see them here!")
            return
        
        # Convert to DataFrame
        df = pd.DataFrame(records)
        
        # Format display
        st.subheader(f"📋 Total Records: {len(records)}")
        
        # Display dataframe
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("ID", format="%d"),
                "confidence_score": st.column_config.NumberColumn("Confidence", format="%.2f"),
                "created_at": st.column_config.DatetimeColumn("Created At", format="YYYY-MM-DD HH:mm:ss"),
                "certificate_id": st.column_config.TextColumn("Certificate ID"),
            }
        )
        
        # Download button
        st.markdown("---")
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download as CSV",
            data=csv,
            file_name=f"certificates_export_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        
    except Exception as e:
        st.error(f"❌ Error loading database: {str(e)}")
        st.exception(e)


if __name__ == "__main__":
    main()


