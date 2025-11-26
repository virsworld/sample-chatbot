"""
FastAPI Backend for RAG Chatbot
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from io import BytesIO

from pdf_processor import pdf_processor
from vector_store import vector_store
from rag_pipeline import rag_pipeline

# Initialize FastAPI app
app = FastAPI(
    title="RAG Chatbot API",
    description="A Retrieval-Augmented Generation chatbot with PDF knowledge base",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    chat_history: Optional[List[ChatMessage]] = None
    use_reranker: Optional[bool] = True


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    retrieved_documents: int


class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_created: int


class StatsResponse(BaseModel):
    total_vectors: int
    index_fullness: float
    dimension: int

# Chat endpoint
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a question to the RAG chatbot
    """
    try:
        # Convert chat history to the expected format
        history = None
        if request.chat_history:
            history = [{"role": msg.role, "content": msg.content} for msg in request.chat_history]
        
        # Execute RAG pipeline
        result = rag_pipeline.query(
            question=request.question,
            chat_history=history,
            use_reranker=request.use_reranker
        )
        
        return ChatResponse(**result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# PDF upload endpoint
@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF file to add to the knowledge base
    """
    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")
    
    try:
        # Read file content
        content = await file.read()
        pdf_file = BytesIO(content)
        
        # Process PDF into chunks
        chunks = pdf_processor.process_pdf(pdf_file, file.filename)
        
        if not chunks:
            raise HTTPException(status_code=400, detail="No text could be extracted from the PDF")
        
        # Upsert chunks to vector store
        num_chunks = vector_store.upsert_documents(chunks)
        
        return UploadResponse(
            message="PDF successfully processed and added to knowledge base",
            filename=file.filename,
            chunks_created=num_chunks
        )
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


# Delete document endpoint
@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    """
    Delete all chunks associated with a specific document
    """
    try:
        deleted_count = vector_store.delete_by_source(filename)
        return {
            "message": f"Deleted document: {filename}",
            "filename": filename,
            "chunks_deleted": deleted_count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Stats endpoint
@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get statistics about the vector store
    """
    try:
        stats = vector_store.get_stats()
        return StatsResponse(
            total_vectors=stats.get("total_vectors", 0),
            index_fullness=stats.get("index_fullness", 0.0),
            dimension=stats.get("dimension", 1536)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# List documents endpoint
@app.get("/documents")
async def list_documents():
    """
    List all unique document sources in the knowledge base
    """
    try:
        sources = vector_store.list_sources()
        return {"documents": sources}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))