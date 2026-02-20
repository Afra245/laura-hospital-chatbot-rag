"""
LAURA Configuration - Load from environment.
Supports Gemini (default) or OpenAI - set LLM_PROVIDER in .env
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Paths (relative to project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
HOSPITAL_DATA_DIR = PROJECT_ROOT / "hospital_data"
FAISS_INDEX_PATH = PROJECT_ROOT / "faiss_index"
FAISS_INDEX_PATH.mkdir(exist_ok=True)

# LLM Config
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Embedding model (must match build script)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# RAG settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K_RETRIEVAL = 4
SIMILARITY_THRESHOLD = 0.5

# Conversation memory
MAX_HISTORY_MESSAGES = 6  # Last 3 exchanges (user + assistant)
