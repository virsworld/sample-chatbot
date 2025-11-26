"""
Configuration settings for the RAG Chatbot
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")
EMBEDDING_MODEL = "text-embedding-3-small"  # Cost-effective, good performance
GENERATION_MODEL = "gpt-3.5-turbo"  # Free tier friendly

# Pinecone Configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "your-pinecone-api-key-here")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-chatbot-index")

# Embedding dimensions for text-embedding-3-small
EMBEDDING_DIMENSION = 1536

# Chunking Configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Retrieval Configuration
TOP_K_RETRIEVAL = 10  # Number of chunks to retrieve
TOP_K_RERANK = 5  # Number of chunks after reranking

# Reranker model (free, runs locally)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
