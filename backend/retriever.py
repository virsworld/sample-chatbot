"""
Retriever Service - combines vector search and reranking
"""
from typing import List, Dict, Any, Optional
from vector_store import vector_store
from reranker import get_reranker
from config import settings


class Retriever:
    """
    Retriever that performs:
    1. Initial vector similarity search (fast, approximate)
    2. Reranking with cross-encoder (slower, more accurate)
    """
    
    def __init__(self):
        self.top_k_retrieval = settings.TOP_K_RETRIEVAL
        self.top_k_rerank = settings.TOP_K_RERANK
    
    def retrieve(
        self,
        query: str,
        use_reranker: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: The user's query
            use_reranker: Whether to apply reranking
            
        Returns:
            List of relevant documents
        """
        # Step 1: Vector similarity search
        candidates = vector_store.search(
            query=query,
            top_k=self.top_k_retrieval
        )
        
        print(f"DEBUG Retriever: Found {len(candidates)} candidates for query: '{query[:50]}...'")
        if candidates:
            print(f"DEBUG Retriever: Top result score: {candidates[0].get('score', 'N/A')}")
        
        if not candidates:
            return []
        
        # Step 2: Rerank if enabled
        if use_reranker and len(candidates) > 1:
            reranker = get_reranker()
            results = reranker.rerank(
                query=query,
                documents=candidates,
                top_k=self.top_k_rerank
            )
        else:
            results = candidates[:self.top_k_rerank]
        
        return results
    
    def retrieve_simple(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Simple retrieval without reranking (faster)
        """
        return vector_store.search(
            query=query,
            top_k=top_k
        )


# Singleton instance
retriever = Retriever()
