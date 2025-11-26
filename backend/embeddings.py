"""
OpenAI Embedding Service
"""
from openai import OpenAI
from typing import List
from config import settings


class EmbeddingService:
    """Service for generating embeddings using OpenAI"""
    
    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_EMBEDDING_MODEL
    
    def get_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        text = text.replace("\n", " ")
        response = self.client.embeddings.create(
            input=[text],
            model=self.model
        )
        return response.data[0].embedding
    
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        # Clean texts
        cleaned_texts = [text.replace("\n", " ") for text in texts]
        
        # OpenAI allows batch embedding
        response = self.client.embeddings.create(
            input=cleaned_texts,
            model=self.model
        )
        
        # Sort by index to maintain order
        embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
        return embeddings
    
    # Aliases for compatibility with vector_store.py
    def embed_query(self, text: str) -> List[float]:
        """Alias for get_embedding"""
        return self.get_embedding(text)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Alias for get_embeddings"""
        return self.get_embeddings(texts)


# Singleton instance
embedding_service = EmbeddingService()
