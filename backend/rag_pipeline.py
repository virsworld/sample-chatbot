"""
RAG Pipeline - Orchestrates the full RAG flow
"""
from typing import List, Dict, Any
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
            # Source can be at top level or in metadata
            source = doc.get("source") or doc.get("metadata", {}).get("source", "Unknown")
            if source and source not in sources:
                sources.append(source)
        
        print(f"DEBUG: Retrieved {len(documents)} documents, sources: {sources}")
        
        return {
            "answer": answer,
            "sources": sources,
            "retrieved_documents": len(documents)
        }


# Singleton instance
rag_pipeline = RAGPipeline()
