"""
LAURA - FastAPI backend.
POST /chat for chatbot queries. Loads FAISS on startup.
"""
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import MAX_HISTORY_MESSAGES
from app.rag import load_vector_store, query as rag_query

# Request/Response models
class ChatRequest(BaseModel):
    question: str
    chat_history: Optional[List[dict]] = None


class ChatResponse(BaseModel):
    response: str
    timestamp: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load FAISS index on startup."""
    try:
        load_vector_store()
        print("[LAURA] FAISS vector store loaded successfully.")
    except FileNotFoundError as e:
        print(f"[LAURA] WARNING: {e}")
        print("[LAURA] Run: python scripts/build_embeddings.py")
    yield
    # Cleanup on shutdown (if any)
    pass


app = FastAPI(
    title="LAURA - Hospital AI Assistant",
    description="Local Assistant for Unified Responsive Aid",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "LAURA API running", "docs": "/docs"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Process user question and return LAURA's response."""
    question = (request.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        # Pass last 3 messages for context (conversation memory)
        history = request.chat_history or []
        history = history[-MAX_HISTORY_MESSAGES:] if history else []
        response_text = rag_query(question, chat_history=history)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Vector database not loaded. Run: python scripts/build_embeddings.py",
        )
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

    return ChatResponse(
        response=response_text,
        timestamp=datetime.utcnow().isoformat() + "Z",
    )
