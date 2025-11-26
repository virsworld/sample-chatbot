"""
Reranker Service using Cross-Encoder
"""
from sentence_transformers import CrossEncoder
from typing import List, Dict, Any
from config import settings


class Reranker:
    """
    Reranker using a cross-encoder model.
    This provides more accurate relevance scoring than vector similarity alone.
    Uses a free, locally-run model.
    """
    
    def __init__(self):
        print(f"Loading reranker model: {settings.RERANKER_MODEL}")
        self.model = CrossEncoder(settings.RERANKER_MODEL, max_length=512)
        print("Reranker model loaded successfully")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Rerank documents based on relevance to the query
        
        Args:
            query: The user's query
            documents: List of documents with 'text' field
            top_k: Number of top documents to return
            
        Returns:
            Reranked list of documents (top_k)
        """
        if not documents:
            return []
        
        # Prepare pairs for cross-encoder
        pairs = [(query, doc["text"]) for doc in documents]
        
        # Get relevance scores
        scores = self.model.predict(pairs)
        
        # Add rerank scores to documents
        for i, doc in enumerate(documents):
            doc["rerank_score"] = float(scores[i])
        
        # Sort by rerank score (descending) and return top_k
        reranked = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
        
        return reranked[:top_k]


# Singleton instance (lazy loaded to avoid slow startup)
_reranker = None

def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker
