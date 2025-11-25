"""
Database module for certificate data storage using MongoDB.

This module provides functions to initialize the database, save certificate data,
and retrieve certificate records.
"""

import pymongo
import os
from datetime import datetime
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

from .schemas import CertificateData

# Load environment variables
load_dotenv()

# MongoDB connection settings
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "certificate_db"
COLLECTION_NAME = "certificates"

# Global client and database references (initialized on first use)
_client = None
_db = None
_collection = None


def get_client():
    """Get or create MongoDB client connection."""
    global _client
    if _client is None:
        _client = pymongo.MongoClient(MONGO_URI)
    return _client


def get_database():
    """Get or create database reference."""
    global _db
    if _db is None:
        client = get_client()
        _db = client[DB_NAME]
    return _db


def get_collection():
    """Get or create collection reference."""
    global _collection
    if _collection is None:
        db = get_database()
        _collection = db[COLLECTION_NAME]
    return _collection


def init_db() -> bool:
    """
    Initialize the database connection and verify it's working.
    
    MongoDB creates collections lazily, so this function just verifies
    the connection by running a ping command.
    
    Returns:
        True if connection successful, False otherwise.
        Does not raise exceptions - returns False on error to allow app to start.
    """
    try:
        client = get_client()
        # Ping the server to verify connection
        client.admin.command('ping')
        print(f"✅ Successfully connected to MongoDB at {MONGO_URI}")
        print(f"✅ Using database: {DB_NAME}, collection: {COLLECTION_NAME}")
        return True
    except (pymongo.errors.ConnectionFailure, pymongo.errors.ServerSelectionTimeoutError) as e:
        print(f"⚠️ Warning: Could not connect to MongoDB at {MONGO_URI}")
        print(f"   Error: {e}")
        print(f"   The app will start, but database operations will fail until MongoDB is available.")
        return False
    except Exception as e:
        print(f"⚠️ Warning: Error initializing database: {e}")
        print(f"   The app will start, but database operations may fail.")
        return False


def save_certificate(data: CertificateData) -> str:
    """
    Save a certificate data record to the database.
    
    Args:
        data: CertificateData object containing the certificate information
        
    Returns:
        The ID of the inserted record as a string (MongoDB ObjectId converted to string)
        
    Raises:
        pymongo.errors.PyMongoError: If database operation fails
        ConnectionError: If MongoDB is not available
    """
    try:
        collection = get_collection()
        
        # Convert Pydantic model to dictionary
        certificate_dict = data.model_dump()
        
        # Add created_at timestamp (UTC)
        certificate_dict['created_at'] = datetime.utcnow()
        
        # Insert into collection
        result = collection.insert_one(certificate_dict)
        
        # Return the ObjectId as a string
        return str(result.inserted_id)
        
    except (pymongo.errors.ConnectionFailure, pymongo.errors.ServerSelectionTimeoutError) as e:
        raise ConnectionError(
            f"MongoDB is not available. Please ensure MongoDB is running at {MONGO_URI}. "
            f"Original error: {e}"
        ) from e
    except pymongo.errors.PyMongoError as e:
        raise pymongo.errors.PyMongoError(f"Failed to save certificate: {e}") from e
    except Exception as e:
        raise Exception(f"Unexpected error saving certificate: {e}") from e


def fetch_all_certificates() -> List[Dict[str, Any]]:
    """
    Fetch all certificate records from the database.
    
    Returns:
        List of dictionaries, each representing a certificate record.
        Each dictionary contains: id (as string), recipient_name, issuing_organization,
        certificate_title, issue_date, certificate_id, confidence_score, created_at.
        Ready for use with pandas DataFrame or Streamlit display.
        Results are sorted by created_at descending (newest first).
        
    Raises:
        pymongo.errors.PyMongoError: If database operation fails
        ConnectionError: If MongoDB is not available
    """
    try:
        collection = get_collection()
        
        # Query all documents, sorted by created_at descending
        cursor = collection.find().sort("created_at", -1)
        
        # Convert MongoDB documents to dictionaries
        records = []
        for doc in cursor:
            # Convert ObjectId to string for JSON serialization
            record = {
                'id': str(doc['_id']),  # Convert ObjectId to string
                'recipient_name': doc.get('recipient_name', ''),
                'issuing_organization': doc.get('issuing_organization', ''),
                'certificate_title': doc.get('certificate_title', ''),
                'issue_date': doc.get('issue_date', ''),
                'certificate_id': doc.get('certificate_id'),
                'confidence_score': doc.get('confidence_score', 0.0),
                'created_at': doc.get('created_at', datetime.utcnow())
            }
            records.append(record)
        
        return records
        
    except (pymongo.errors.ConnectionFailure, pymongo.errors.ServerSelectionTimeoutError) as e:
        raise ConnectionError(
            f"MongoDB is not available. Please ensure MongoDB is running at {MONGO_URI}. "
            f"Original error: {e}"
        ) from e
    except pymongo.errors.PyMongoError as e:
        raise pymongo.errors.PyMongoError(f"Failed to fetch certificates: {e}") from e
    except Exception as e:
        raise Exception(f"Unexpected error fetching certificates: {e}") from e
