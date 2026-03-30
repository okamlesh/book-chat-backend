# Book Chat Backend

FastAPI + LangGraph + RAG backend for chatting with
**"From Unconsciousness to Consciousness"** using Claude.

## Tech Stack

- **FastAPI** — REST API framework
- **LangChain** — RAG chain and LLM orchestration
- **Claude (Anthropic)** — Answer generation
- **OpenAI Embeddings** — text-embedding-3-small
- **Chroma** — Local vector database
- **PyMuPDF** — PDF text extraction

## Project Structure
```
book-chat-backend/
├── ingest.py        ← Run once — PDF → Chroma DB
├── rag_chain.py     ← RAG chain with Claude
├── main.py          ← FastAPI app
├── requirements.txt
├── Dockerfile
├── .env             ← not committed
└── .gitignore
```

## Setup

### 1. Clone and create virtual environment
```bash
git clone https://github.com/your-username/book-chat-backend
cd book-chat-backend
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

### 2. Create `.env` file
```
ANTHROPIC_API_KEY=your-anthropic-key
OPENAI_API_KEY=your-openai-key
```

### 3. Add your PDF

Copy your PDF into the project root and name it:
```
From_Unconsciousness_to_Consciousness.pdf
```

### 4. Run ingestion (once)
```bash
python ingest.py
```

This creates `chroma_db/` with 1871 chunks from the book.

### 5. Start the API
```bash
uvicorn main:app --reload --port 8000
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | API info |
| GET | `/health` | Health check |
| GET | `/stats` | Book and DB stats |
| POST | `/chat` | Ask a question |

### POST `/chat`

**Request:**
```json
{
  "message": "What does the book say about meditation?"
}
```

**Response:**
```json
{
  "answer": "According to the book...",
  "sources": [
    { "page": 45, "snippet": "..." }
  ],
  "timestamp": "2026-03-30T10:30:00",
  "status": "success"
}
```

## Docker
```bash
docker build -t book-chat-backend .
docker run -p 8000:8000 --env-file .env book-chat-backend
```

## How It Works
```
User question
    ↓
Embed question (OpenAI text-embedding-3-small)
    ↓
Find top 4 similar chunks from Chroma DB (1871 chunks)
    ↓
Inject chunks as context into Claude prompt
    ↓
Claude generates answer from book content only
    ↓
Return answer + source page numbers
```

## Notes

- The PDF is not committed to GitHub (copyright)
- `chroma_db/` is not committed — run `ingest.py` to rebuild
- Answers are strictly from the book — Claude will say so if not found