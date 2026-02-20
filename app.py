"""
LAURA - Hospital Help Desk Assistant
FastAPI REST API
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.rag_engine import query

CHROMA_PATH = Path(__file__).resolve().parent / "chroma_db"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Check ChromaDB exists at startup."""
    if not CHROMA_PATH.exists():
        print("WARNING: ChromaDB not found. Run: python build_index.py")
    else:
        print("LAURA ready. ChromaDB loaded.")
    yield


app = FastAPI(
    title="LAURA - Hospital Help Desk",
    description="Local Assistant for Unified Responsive Aid",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.get("/")
def root():
    return {"message": "LAURA API", "docs": "/docs"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """POST /chat - Input: {message}, Output: {reply}"""
    if not request.message or not str(request.message).strip():
        raise HTTPException(status_code=400, detail="message cannot be empty")

    try:
        reply = query(str(request.message).strip())
        return ChatResponse(reply=reply)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Database not found. Run: python build_index.py",
        )
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
