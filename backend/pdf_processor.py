"""
PDF Processing Service
"""
from PyPDF2 import PdfReader
from typing import List, Dict, Any
from io import BytesIO
import uuid
import config


class PDFProcessor:
    """Service for processing PDF files into chunks"""
    
    def __init__(self):
        self.chunk_size = config.CHUNK_SIZE
        self.chunk_overlap = config.CHUNK_OVERLAP
    
    def extract_text(self, pdf_file: BytesIO) -> str:
        """Extract all text from a PDF file"""
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    
    def chunk_text(self, text: str, source: str) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks
        
        Args:
            text: The full text to chunk
            source: Source identifier (filename)
            
        Returns:
            List of document chunks with metadata
        """
        # Clean the text
        text = text.strip()
        if not text:
            return []
        
        # Split into chunks with overlap
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            # Try to break at a sentence or word boundary
            if end < len(text):
                # Look for last period, question mark, or exclamation
                last_sentence = max(
                    chunk_text.rfind(". "),
                    chunk_text.rfind("? "),
                    chunk_text.rfind("! "),
                    chunk_text.rfind("\n")
                )
                if last_sentence > self.chunk_size // 2:
                    chunk_text = chunk_text[:last_sentence + 1]
                    end = start + last_sentence + 1
            
            # Create chunk document
            chunk_id = f"{source}_{chunk_index}_{uuid.uuid4().hex[:8]}"
            chunks.append({
                "id": chunk_id,
                "text": chunk_text.strip(),
                "metadata": {
                    "source": source,
                    "chunk_index": chunk_index,
                }
            })
            
            # Move start position with overlap
            start = end - self.chunk_overlap if end < len(text) else len(text)
            chunk_index += 1
        
        return chunks
    
    def process_pdf(self, pdf_file: BytesIO, filename: str) -> List[Dict[str, Any]]:
        """
        Process a PDF file into chunks ready for embedding
        
        Args:
            pdf_file: PDF file as BytesIO
            filename: Original filename
            
        Returns:
            List of document chunks
        """
        # Extract text
        text = self.extract_text(pdf_file)
        
        if not text.strip():
            raise ValueError("Could not extract text from PDF. The file may be empty or image-based.")
        
        # Chunk the text
        chunks = self.chunk_text(text, filename)
        
        return chunks


# Singleton instance
pdf_processor = PDFProcessor()
