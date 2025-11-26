"""
Retriever Service - combines vector search and reranking
"""
from typing import List, Dict, Any, Optional
from vector_store import vector_store
from reranker import get_reranker
import config


class Retriever:
    """
    Retriever that performs:
    1. Initial vector similarity search (fast, approximate)
    2. Reranking with cross-encoder (slower, more accurate)
    """
    
    def __init__(self):
        self.top_k_retrieval = config.TOP_K_RETRIEVAL
        self.top_k_rerank = config.TOP_K_RERANK
    
    def retrieve(
        self,
        query: str,
        namespace: str = "default",
        use_reranker: bool = True,
        filter: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: The user's query
            namespace: Pinecone namespace
            use_reranker: Whether to apply reranking
            filter: Optional metadata filter
            
        Returns:
            List of relevant documents
        """
        # Step 1: Vector similarity search
        candidates = vector_store.query(
            query_text=query,
            top_k=self.top_k_retrieval,
            namespace=namespace,
            filter=filter
        )
        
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
        namespace: str = "default"
    ) -> List[Dict[str, Any]]:
        """
        Simple retrieval without reranking (faster)
        """
        return vector_store.query(
            query_text=query,
            top_k=top_k,
            namespace=namespace
        )


# Singleton instance
retriever = Retriever()
