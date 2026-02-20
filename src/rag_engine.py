"""
LAURA RAG Engine - ChromaDB + LangChain + Gemini.
Returns query(question: str) -> str
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOSPITAL_DATA = PROJECT_ROOT / "hospital_data"
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION = "laura_hospital_kb"

# Messages
MEDICAL_REFUSAL = (
    "I cannot provide medical advice. Please consult a doctor."
)
NO_ANSWER_FALLBACK = (
    "I couldn't find that information in our hospital records. "
    "Please contact reception."
)

MEDICAL_PATTERNS = re.compile(
    r"\b(diagnos|symptom|treat|medicine|medication|drug|dosage|prescribe|"
    r"condition|disease|illness|cure|therapy|recommend.*medicine|"
    r"what.*wrong|what.*cause|interpret|medical advice)\b",
    re.IGNORECASE,
)

_db = None
_chain = None


def _is_medical_query(text: str) -> bool:
    return bool(MEDICAL_PATTERNS.search(text or ""))


def _get_db():
    """Load ChromaDB vector store."""
    global _db
    if _db is not None:
        return _db

    if not CHROMA_PATH.exists():
        raise FileNotFoundError(
            f"ChromaDB not found at {CHROMA_PATH}. Run: python build_index.py"
        )

    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    _db = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
    )
    return _db


def _get_chain():
    """Build retrieval + LLM chain."""
    global _chain
    if _chain is not None:
        return _chain

    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set in .env")

    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0.1,
    )

    prompt = PromptTemplate(
        template="""You are LAURA, a hospital help desk assistant. Answer ONLY using the context below. Be brief and professional. Never give medical advice.

Context:
{context}

Question: {question}

Answer (from context only, or say you don't know):""",
        input_variables=["context", "question"],
    )

    retriever = _get_db().as_retriever(search_kwargs={"k": 4})
    _chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    return _chain


def query(question: str) -> str:
    """
    Process user question and return LAURA's reply.
    """
    q = (question or "").strip()
    if not q:
        return NO_ANSWER_FALLBACK

    if _is_medical_query(q):
        return MEDICAL_REFUSAL

    try:
        chain = _get_chain()
        result = chain.invoke({"query": q})
        answer = result.get("result", "")
        sources = result.get("source_documents", [])

        if not sources or not answer or "don't know" in answer.lower():
            return NO_ANSWER_FALLBACK

        return answer
    except Exception as e:
        return f"Error: {str(e)}. Ensure GOOGLE_API_KEY is set and run: python build_index.py"
