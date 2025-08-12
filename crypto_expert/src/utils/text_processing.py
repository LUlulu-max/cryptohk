from typing import Optional, List, Dict, Any
import re
import unicodedata
import os
from dotenv import load_dotenv


# Load environment variables
load_dotenv("config/.env")


def clean_text(text: str) -> str:
    """Clean and normalize text."""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Normalize unicode
    text = unicodedata.normalize('NFKD', text)
    
    # Remove non-printable characters
    text = ''.join(char for char in text if char.isprintable() or char.isspace())
    
    return text.strip()


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    """Split text into overlapping chunks."""
    if chunk_size is None:
        chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    if overlap is None:
        overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to break at sentence boundaries
        if end < len(text):
            # Look for sentence ending within last 100 characters
            sentence_end = text.rfind('.', start, end)
            if sentence_end > start + chunk_size - 100:
                end = sentence_end + 1
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
        if start >= len(text):
            break
    
    return chunks




def truncate_response(text: str, max_length: int = None) -> str:
    """Truncate response to maximum length."""
    if max_length is None:
        max_length = int(os.getenv("MAX_RESPONSE_LENGTH", "8000"))
    
    if len(text) <= max_length:
        return text
    
    # Try to break at sentence boundary
    truncated = text[:max_length]
    last_sentence = truncated.rfind('.')
    
    if last_sentence > max_length - 100:
        return truncated[:last_sentence + 1]
    
    return truncated + "..."


def extract_metadata_from_filename(filename: str) -> Dict[str, Any]:
    """Extract metadata from filename patterns."""
    metadata = {
        "filename": filename,
        "file_extension": filename.split('.')[-1].lower() if '.' in filename else ""
    }
    
    # Extract common patterns
    if 'whitepaper' in filename.lower():
        metadata['document_type'] = 'whitepaper'
    elif 'research' in filename.lower():
        metadata['document_type'] = 'research'
    elif 'tutorial' in filename.lower():
        metadata['document_type'] = 'tutorial'
    elif 'guide' in filename.lower():
        metadata['document_type'] = 'guide'
    else:
        metadata['document_type'] = 'general'
    
    # Extract year if present
    year_match = re.search(r'\b(20[0-2][0-9])\b', filename)
    if year_match:
        metadata['year'] = int(year_match.group(1))
    
    return metadata


def sanitize_user_input(text: str) -> str:
    """Sanitize user input for safety."""
    # Remove potential harmful patterns
    text = re.sub(r'<[^>]*>', '', text)  # Remove HTML tags
    text = re.sub(r'[^\w\s\-_.,!?()]', '', text)  # Keep only safe characters
    
    # Limit length
    if len(text) > 4000:
        text = text[:4000]
    
    return clean_text(text)


def format_sources(sources: List[str]) -> List[str]:
    """Format source references for display."""
    formatted = []
    for source in sources:
        # Extract meaningful part of source
        if '/' in source:
            source = source.split('/')[-1]
        if len(source) > 50:
            source = source[:47] + "..."
        formatted.append(source)
    
    return list(set(formatted))  # Remove duplicates
