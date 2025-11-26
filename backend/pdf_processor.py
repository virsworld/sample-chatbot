"""PDF processing and text chunking service."""

from PyPDF2 import PdfReader
from typing import List, Dict, Any
import re
import uuid


class PDFProcessor:
    """Handles PDF text extraction and chunking."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text(self, pdf_file) -> str:
        """Extract text from a PDF file."""
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    
    def clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def chunk_text(self, text: str, source: str) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks with metadata."""
        if not text:
            return []
        
        # Clean the text first
        text = self.clean_text(text)
        
        chunks = []
        start = 0
        text_length = len(text)
        chunk_index = 0
        
        while start < text_length:
            # Find the end of this chunk
            end = start + self.chunk_size
            
            # If we're not at the end, try to break at a sentence boundary
            if end < text_length:
                # Look for sentence endings within the last 100 characters
                search_start = max(end - 100, start)
                last_period = text.rfind('. ', search_start, end)
                last_question = text.rfind('? ', search_start, end)
                last_exclaim = text.rfind('! ', search_start, end)
                
                # Use the latest sentence boundary found
                break_point = max(last_period, last_question, last_exclaim)
                if break_point > start:
                    end = break_point + 1
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_id = f"{source}_{chunk_index}_{uuid.uuid4().hex[:8]}"
                chunks.append({
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "source": source,
                        "chunk_index": chunk_index,
                    }
                })
                chunk_index += 1
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start <= 0 or start >= text_length:
                break
            # Prevent infinite loop
            if end >= text_length:
                break
        
        return chunks
    
    def process_pdf(self, pdf_file, filename: str) -> List[Dict[str, Any]]:
        """Extract and chunk text from a PDF file."""
        text = self.extract_text(pdf_file)
        if not text.strip():
            raise ValueError("Could not extract text from PDF. The file may be empty or image-based.")
        return self.chunk_text(text, filename)


# Singleton instance
pdf_processor = PDFProcessor()