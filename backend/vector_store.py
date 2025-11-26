"""Pinecone Vector Store Service."""

from pinecone import Pinecone, ServerlessSpec
from typing import List, Dict, Any, Optional
from config import settings
from embeddings import embedding_service


class VectorStore:
    """Handles all Pinecone vector database operations."""
    
    def __init__(self):
        # Initialize Pinecone client
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index_name = settings.PINECONE_INDEX_NAME
        self.dimension = 1536  # OpenAI text-embedding-3-small dimension
        
        # Create index if it doesn't exist
        self._ensure_index_exists()
        
        # Connect to the index
        self.index = self.pc.Index(self.index_name)
        
        # Check index info
        try:
            index_info = self.pc.describe_index(self.index_name)
            print(f"Connected to Pinecone index: {self.index_name}")
            print(f"Index dimension: {index_info.dimension}")
            print(f"Index metric: {index_info.metric}")
            if index_info.dimension != self.dimension:
                print(f"WARNING: Index dimension ({index_info.dimension}) doesn't match expected ({self.dimension})!")
        except Exception as e:
            print(f"Could not get index info: {e}")
    
    def _ensure_index_exists(self):
        """Create the index if it doesn't exist."""
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"  # Free tier region
                )
            )
            print(f"Created new Pinecone index: {self.index_name}")
    
    def upsert_documents(self, documents: List[Dict[str, Any]]) -> int:
        """
        Embed and upsert documents to Pinecone.
        
        Args:
            documents: List of dicts with 'id', 'text', and 'metadata' keys
            
        Returns:
            Number of documents upserted
        """
        if not documents:
            return 0
        
        # Extract texts for embedding
        texts = [doc["text"] for doc in documents]
        
        # Generate embeddings
        embeddings = embedding_service.embed_documents(texts)
        
        # Prepare vectors for upsert
        vectors = []
        for doc, embedding in zip(documents, embeddings):
            vectors.append({
                "id": doc["id"],
                "values": embedding,
                "metadata": {
                    **doc["metadata"],
                    "text": doc["text"]  # Store text in metadata for retrieval
                }
            })
        
        # Upsert in batches of 100
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch, namespace="test")
        
        return len(vectors)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query string
            top_k: Number of results to return
            
        Returns:
            List of matching documents with scores
        """
        # Check index stats first
        stats = self.index.describe_index_stats()
        print(f"DEBUG VectorStore: Index has {stats.total_vector_count} total vectors")
        print(f"DEBUG VectorStore: Namespaces: {stats.namespaces}")
        
        # Generate query embedding
        query_embedding = embedding_service.embed_query(query)
        print(f"DEBUG VectorStore: Generated query embedding of length {len(query_embedding)}")
        
        # Search Pinecone - explicitly query the test namespace
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            namespace="test",
            include_metadata=True
        )
        
        print(f"DEBUG VectorStore: Query returned {len(results.matches)} matches")
        
        # If no results, try listing some vectors to debug
        if len(results.matches) == 0:
            print("DEBUG VectorStore: No matches found, checking if vectors exist...")
            # Try a random vector query to see if anything comes back
            try:
                test_results = self.index.query(
                    vector=[0.1] * 1536,
                    top_k=1,
                    namespace="test",
                    include_metadata=True
                )
                print(f"DEBUG VectorStore: Test query returned {len(test_results.matches)} matches")
                if test_results.matches:
                    print(f"DEBUG VectorStore: Sample vector metadata: {test_results.matches[0].metadata}")
            except Exception as e:
                print(f"DEBUG VectorStore: Test query failed: {e}")
        
        # Format results
        documents = []
        for match in results.matches:
            documents.append({
                "id": match.id,
                "score": match.score,
                "text": match.metadata.get("text", ""),
                "source": match.metadata.get("source", "unknown"),
                "metadata": match.metadata
            })
        
        return documents
    
    def delete_by_source(self, source: str) -> int:
        """
        Delete all vectors associated with a source document.
        
        Args:
            source: The source filename to delete
            
        Returns:
            Number of vectors deleted
        """
        # Pinecone serverless doesn't support delete by metadata filter directly
        # We need to query first and then delete by IDs
        try:
            # Query to find vectors with this source
            results = self.index.query(
                vector=[0.0] * self.dimension,  # Dummy vector
                top_k=10000,
                namespace="test",
                include_metadata=True,
                filter={"source": {"$eq": source}}
            )
            
            deleted_count = 0
            if results.matches:
                ids_to_delete = [match.id for match in results.matches]
                self.index.delete(ids=ids_to_delete, namespace="test")
                deleted_count = len(ids_to_delete)
                print(f"Deleted {deleted_count} vectors for source: {source}")
            else:
                print(f"No vectors found for source: {source}")
            
            return deleted_count
        except Exception as e:
            print(f"Error deleting documents: {e}")
            raise e
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get index statistics.
        
        Returns:
            Dictionary with index stats
        """
        try:
            stats = self.index.describe_index_stats()
            # Get vector count for the "test" namespace specifically
            namespace_stats = stats.namespaces.get("test", {})
            vector_count = namespace_stats.get("vector_count", 0) if namespace_stats else 0
            return {
                "total_vectors": vector_count,
                "index_fullness": stats.index_fullness if hasattr(stats, 'index_fullness') else 0.0,
                "dimension": self.dimension
            }
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {
                "total_vectors": 0,
                "index_fullness": 0.0,
                "dimension": self.dimension
            }
    
    def list_sources(self) -> List[str]:
        """
        List all unique document sources.
        Note: This is limited due to Pinecone's query limitations.
        
        Returns:
            List of source filenames
        """
        try:
            # Query with a dummy vector to get some results
            # This is a workaround - in production, track sources separately
            results = self.index.query(
                vector=[0.0] * self.dimension,
                top_k=10000,
                namespace="test",
                include_metadata=True
            )
            
            sources = set()
            for match in results.matches:
                if "source" in match.metadata:
                    sources.add(match.metadata["source"])
            
            return sorted(list(sources))
        except Exception as e:
            print(f"Error listing sources: {e}")
            return []


# Singleton instance
vector_store = VectorStore()