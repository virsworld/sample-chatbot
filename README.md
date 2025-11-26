# RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot with PDF knowledge base support. Built with FastAPI backend and vanilla HTML/CSS/JS frontend.

## Architecture

```
┌─────────────────┐     ┌──────────────────────────────────────────┐
│                 │     │              FastAPI Backend              │
│    Frontend     │────▶│                                          │
│  (HTML/JS/CSS)  │     │  ┌─────────┐  ┌──────────┐  ┌─────────┐  │
│                 │     │  │   PDF   │  │ Embedder │  │  Vector │  │
└─────────────────┘     │  │Processor│  │ (OpenAI) │  │  Store  │  │
                        │  └─────────┘  └──────────┘  │(Pinecone│  │
                        │                             └─────────┘  │
                        │  ┌─────────────────────────────────────┐ │
                        │  │           RAG Pipeline              │ │
                        │  │  ┌──────────┐ ┌────────┐ ┌────────┐│ │
                        │  │  │Retriever │▶│Reranker│▶│Generator││ │
                        │  │  │(Pinecone)│ │(Cross- │ │(OpenAI)│ │ │
                        │  │  │          │ │Encoder)│ │        │ │ │
                        │  │  └──────────┘ └────────┘ └────────┘│ │
                        │  └─────────────────────────────────────┘ │
                        └──────────────────────────────────────────┘
```

## Components

| Component | Technology | Notes |
|-----------|------------|-------|
| **Vector Database** | Pinecone | Free tier: 1 index, 100K vectors |
| **Embedding Model** | OpenAI `text-embedding-3-small` | Cost-effective, 1536 dimensions |
| **Retriever** | Pinecone vector search | Fast approximate nearest neighbor |
| **Reranker** | Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) | Free, runs locally |
| **Generator** | OpenAI `gpt-3.5-turbo` | Free tier friendly |
| **Backend** | FastAPI | Python async web framework |
| **Frontend** | HTML/CSS/JS | No framework dependencies |

## Setup

### 1. Prerequisites

- Python 3.9+
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))
- Pinecone account ([Sign up free](https://www.pinecone.io/))

### 2. Backend Setup

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment file and add your credentials
cp .env.example .env
# Edit .env with your API keys
```

### 3. Configure Credentials

Edit `backend/.env`:

```env
OPENAI_API_KEY=sk-your-openai-api-key-here
PINECONE_API_KEY=your-pinecone-api-key-here
PINECONE_INDEX_NAME=rag-chatbot-index
```

### 4. Run the Backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`

### 5. Run the Frontend

Simply open `frontend/index.html` in your browser, or serve it:

```bash
# Using Python's built-in server
cd frontend
python -m http.server 3000
```

Then open `http://localhost:3000` in your browser.

## Usage

### 1. Upload PDFs

- Drag and drop PDF files onto the upload area
- Or click to select files
- PDFs are automatically chunked and embedded

### 2. Ask Questions

- Type your question in the chat input
- The chatbot retrieves relevant chunks from your PDFs
- Reranks them for relevance
- Generates a response with source citations

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/chat` | POST | Send a question, get a response |
| `/chat/stream` | POST | Streaming response |
| `/upload` | POST | Upload a PDF file |
| `/documents/{filename}` | DELETE | Delete a document |
| `/stats` | GET | Get vector store statistics |

### Example Chat Request

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main topic of the documents?",
    "use_reranker": true
  }'
```

## Configuration

Edit `backend/config.py` to customize:

```python
# Embedding settings
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536

# Generation settings
GENERATION_MODEL = "gpt-3.5-turbo"

# Chunking settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Retrieval settings
TOP_K_RETRIEVAL = 10  # Initial retrieval count
TOP_K_RERANK = 5      # After reranking

# Reranker model
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

## Free Tier Limits

### OpenAI
- Free trial: $5 credit
- `text-embedding-3-small`: ~$0.02 per 1M tokens
- `gpt-3.5-turbo`: ~$0.50 per 1M input tokens

### Pinecone
- 1 serverless index
- 2GB storage
- 100K vectors (plenty for testing)

## Project Structure

```
sample_chatbot/
├── backend/
│   ├── main.py           # FastAPI application
│   ├── config.py         # Configuration settings
│   ├── embeddings.py     # OpenAI embedding service
│   ├── vector_store.py   # Pinecone vector store
│   ├── pdf_processor.py  # PDF text extraction & chunking
│   ├── reranker.py       # Cross-encoder reranking
│   ├── retriever.py      # Combined retrieval + reranking
│   ├── generator.py      # OpenAI response generation
│   ├── rag_pipeline.py   # Full RAG orchestration
│   ├── requirements.txt  # Python dependencies
│   ├── .env.example      # Environment template
│   └── .env              # Your credentials (gitignored)
├── frontend/
│   └── index.html        # Complete frontend (HTML/CSS/JS)
└── README.md
```

## Troubleshooting

### "Error connecting to server"
- Make sure the backend is running on port 8000
- Check that CORS is properly configured

### "Could not extract text from PDF"
- The PDF might be image-based (scanned document)
- Try a text-based PDF

### Slow first response
- The reranker model downloads on first use (~100MB)
- Subsequent requests are faster

### Pinecone index creation fails
- Check your API key is correct
- Ensure you haven't exceeded the free tier limit

## License

MIT
