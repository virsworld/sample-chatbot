"""
RAG Pipeline - Orchestrates the full RAG flow
"""
from typing import List, Dict, Any, Generator
from retriever import retriever
from generator import generator


class RAGPipeline:
    """
    Complete RAG Pipeline:
    1. Retrieve relevant documents from vector store
    2. Rerank documents for better relevance
    3. Generate response using LLM with retrieved context
    """
    
    def __init__(self):
        self.retriever = retriever
        self.generator = generator
    
    def query(
        self,
        question: str,
        chat_history: List[Dict[str, str]] = None,
        use_reranker: bool = True,
        namespace: str = "default"
    ) -> Dict[str, Any]:
        """
        Execute the full RAG pipeline
        
        Args:
            question: User's question
            chat_history: Previous conversation messages
            use_reranker: Whether to use reranking
            namespace: Pinecone namespace
            
        Returns:
            Dict with 'answer' and 'sources'
        """
        # Step 1 & 2: Retrieve and rerank
        documents = self.retriever.retrieve(
            query=question,
            namespace=namespace,
            use_reranker=use_reranker
        )
        
        # Step 3: Generate response
        answer = self.generator.generate(
            query=question,
            documents=documents,
            chat_history=chat_history
        )
        
        # Extract sources for citation
        sources = []
        for doc in documents:
            source = doc.get("metadata", {}).get("source", "Unknown")
            if source not in sources:
                sources.append(source)
        
        return {
            "answer": answer,
            "sources": sources,
            "retrieved_documents": len(documents)
        }
    
    def query_stream(
        self,
        question: str,
        chat_history: List[Dict[str, str]] = None,
        use_reranker: bool = True,
        namespace: str = "default"
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Execute RAG pipeline with streaming response
        
        Yields:
            Dicts with 'type' and content
        """
        # Retrieve documents
        documents = self.retriever.retrieve(
            query=question,
            namespace=namespace,
            use_reranker=use_reranker
        )
        
        # Extract sources
        sources = []
        for doc in documents:
            source = doc.get("metadata", {}).get("source", "Unknown")
            if source not in sources:
                sources.append(source)
        
        # Yield metadata first
        yield {
            "type": "metadata",
            "sources": sources,
            "retrieved_documents": len(documents)
        }
        
        # Stream the response
        for chunk in self.generator.generate_stream(
            query=question,
            documents=documents,
            chat_history=chat_history
        ):
            yield {
                "type": "content",
                "content": chunk
            }
        
        # Signal completion
        yield {"type": "done"}


# Singleton instance
rag_pipeline = RAGPipeline()
