"""
FastAPI Backend for RAG Chatbot
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import json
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
    allow_origins=["*"],  # In production, specify your frontend URL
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
    namespaces: dict


# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "RAG Chatbot API"}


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


# Streaming chat endpoint
@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Send a question and receive a streaming response
    """
    async def generate():
        try:
            history = None
            if request.chat_history:
                history = [{"role": msg.role, "content": msg.content} for msg in request.chat_history]
            
            for chunk in rag_pipeline.query_stream(
                question=request.question,
                chat_history=history,
                use_reranker=request.use_reranker
            ):
                yield f"data: {json.dumps(chunk)}\n\n"
        
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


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
    Delete all chunks associated with a document
    """
    try:
        vector_store.delete_by_source(filename)
        return {"message": f"Document '{filename}' deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Stats endpoint
@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """
    Get vector store statistics
    """
    try:
        stats = vector_store.get_stats()
        return StatsResponse(**stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Run with: uvicorn main:app --reload --port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
