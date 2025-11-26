"""
Pinecone Vector Store Service
"""
from pinecone import Pinecone, ServerlessSpec
from typing import List, Dict, Any, Optional
import config
from embeddings import embedding_service
import time


class VectorStore:
    """Service for managing Pinecone vector database"""
    
    def __init__(self):
        self.pc = Pinecone(api_key=config.PINECONE_API_KEY)
        self.index_name = config.PINECONE_INDEX_NAME
        self.index = None
        self._ensure_index_exists()
    
    def _ensure_index_exists(self):
        """Create index if it doesn't exist"""
        try:
            existing_indexes = [idx.name for idx in self.pc.list_indexes()]
            
            if self.index_name not in existing_indexes:
                print(f"Creating new Pinecone index: {self.index_name}")
                self.pc.create_index(
                    name=self.index_name,
                    dimension=config.EMBEDDING_DIMENSION,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"  # Free tier region
                    )
                )
                # Wait for index to be ready
                time.sleep(5)
            
            self.index = self.pc.Index(self.index_name)
            print(f"Connected to Pinecone index: {self.index_name}")
        except Exception as e:
            print(f"Error connecting to Pinecone: {e}")
            raise
    
    def upsert_documents(self, documents: List[Dict[str, Any]], namespace: str = "default") -> int:
        """
        Upsert documents into the vector store
        
        Args:
            documents: List of dicts with 'id', 'text', and optional 'metadata'
            namespace: Namespace for organizing documents
            
        Returns:
            Number of documents upserted
        """
        if not documents:
            return 0
        
        # Extract texts for embedding
        texts = [doc["text"] for doc in documents]
        
        # Generate embeddings
        embeddings = embedding_service.get_embeddings(texts)
        
        # Prepare vectors for upsert
        vectors = []
        for i, doc in enumerate(documents):
            metadata = doc.get("metadata", {})
            metadata["text"] = doc["text"]  # Store text in metadata for retrieval
            
            vectors.append({
                "id": doc["id"],
                "values": embeddings[i],
                "metadata": metadata
            })
        
        # Upsert in batches of 100
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch, namespace=namespace)
        
        return len(vectors)
    
    def query(
        self,
        query_text: str,
        top_k: int = 10,
        namespace: str = "default",
        filter: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Query the vector store for similar documents
        
        Args:
            query_text: The query text
            top_k: Number of results to return
            namespace: Namespace to search in
            filter: Optional metadata filter
            
        Returns:
            List of matching documents with scores
        """
        # Generate query embedding
        query_embedding = embedding_service.get_embedding(query_text)
        
        # Query Pinecone
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True,
            filter=filter
        )
        
        # Format results
        documents = []
        for match in results.matches:
            documents.append({
                "id": match.id,
                "score": match.score,
                "text": match.metadata.get("text", ""),
                "metadata": {k: v for k, v in match.metadata.items() if k != "text"}
            })
        
        return documents
    
    def delete_by_source(self, source: str, namespace: str = "default"):
        """Delete all vectors associated with a source document"""
        try:
            # Delete by metadata filter
            self.index.delete(
                namespace=namespace,
                filter={"source": {"$eq": source}}
            )
            print(f"Deleted vectors for source: {source}")
        except Exception as e:
            print(f"Error deleting vectors: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics"""
        try:
            stats = self.index.describe_index_stats()
            return {
                "total_vectors": stats.total_vector_count,
                "namespaces": dict(stats.namespaces) if stats.namespaces else {}
            }
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {"total_vectors": 0, "namespaces": {}}


# Singleton instance
vector_store = VectorStore()
