# main.py
# FastAPI backend for "From Unconsciousness to Consciousness" book chat.
# Run: uvicorn main:app --reload --port 8000

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from datetime import datetime
from rag_chain import BookRAGChain

# ── Build RAG chain ONCE at startup ────────────────────────────────
print("Starting Book Chat API...")
rag = BookRAGChain()

# ── FastAPI app ─────────────────────────────────────────────────────
app = FastAPI(
    title="From Unconsciousness to Consciousness — Book Chat API",
    description="Chat with the book using Claude + RAG",
    version="1.0.0"
)

# ── CORS — allows frontend to call this API ─────────────────────────
# Without this, browser blocks requests from frontend to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # in production — restrict to your domain
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic Models ─────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Question about the book")

    class Config:
        json_schema_extra = {
            "example": {
                "message": "What does the book say about meditation?"
            }
        }

class SourceModel(BaseModel):
    page:    int
    snippet: str

class ChatResponse(BaseModel):
    answer:    str
    sources:   list[SourceModel]
    timestamp: str
    status:    str = "success"

class StatsResponse(BaseModel):
    book:         str
    total_chunks: int
    top_k:        int
    model:        str
    embeddings:   str

# ── Endpoints ───────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "name":        "Book Chat API",
        "book":        "From Unconsciousness to Consciousness",
        "version":     "1.0.0",
        "docs":        "/docs",
        "health":      "/health",
        "chat":        "POST /chat",
    }

@app.get("/health")
def health():
    return {
        "status":    "healthy",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/stats", response_model=StatsResponse)
def stats():
    return rag.get_stats()

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        result = rag.ask(request.message)

        # Convert sources to Pydantic models
        # Filter out any sources with non-integer page numbers
        sources = []
        for s in result["sources"]:
            try:
                sources.append(SourceModel(
                    page    = int(s["page"]),
                    snippet = s["snippet"]
                ))
            except (ValueError, TypeError):
                continue

        return ChatResponse(
            answer    = result["answer"],
            sources   = sources,
            timestamp = datetime.now().isoformat()
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))