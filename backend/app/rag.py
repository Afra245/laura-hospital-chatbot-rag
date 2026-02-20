"""
LAURA RAG Engine - LangChain + FAISS.
Hospital help-desk only. Strictly refuses medical advice.
"""
import re
from typing import Any, List, Optional

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.config import (
    FAISS_INDEX_PATH,
    EMBEDDING_MODEL,
    LLM_PROVIDER,
    GOOGLE_API_KEY,
    OPENAI_API_KEY,
    TOP_K_RETRIEVAL,
)
from app.prompts import (
    LAURA_SYSTEM_PROMPT,
    MEDICAL_REFUSAL,
    NO_ANSWER_FALLBACK,
)

# Patterns that indicate medical advice requests - refuse immediately
MEDICAL_QUERY_PATTERNS = re.compile(
    r"\b(diagnos|symptom|treat|medicine|medication|drug|dosage|prescribe|"
    r"condition|disease|illness|cure|therapy|recommend.*medicine|"
    r"what.*wrong|what.*cause|what.*mean.*(pain|fever|cough|headache)|"
    r"interpret|result.*meaning|blood.*test.*meaning|"
    r"should i take|can i take|how much.*take|"
    r"medical advice|health advice)\b",
    re.IGNORECASE,
)

# Singleton instances
_vector_store: Optional[FAISS] = None
_qa_chain: Optional[Any] = None


def _is_medical_advice_query(question: str) -> bool:
    """Detect if user is asking for medical advice. Refuse these."""
    return bool(MEDICAL_QUERY_PATTERNS.search(question))


def _get_llm():
    """Initialize LLM based on config (Gemini or OpenAI)."""
    if LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not set in .env")
        return ChatOpenAI(
            model="gpt-4o-mini",
            api_key=OPENAI_API_KEY,
            temperature=0.2,
        )
    else:
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY not set in .env")
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.2,
        )


def load_vector_store() -> FAISS:
    """Load FAISS index from disk. Call on startup."""
    global _vector_store
    if _vector_store is not None:
        return _vector_store

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    index_file = FAISS_INDEX_PATH / "index.faiss"

    if not index_file.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {FAISS_INDEX_PATH}. "
            "Run: python scripts/build_embeddings.py"
        )

    _vector_store = FAISS.load_local(
        str(FAISS_INDEX_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return _vector_store


def get_qa_chain():
    """Build or return cached RetrievalQA chain."""
    global _qa_chain
    if _qa_chain is not None:
        return _qa_chain

    vs = load_vector_store()
    llm = _get_llm()

    prompt = PromptTemplate(
        template=f"{LAURA_SYSTEM_PROMPT}\n\n"
        "Context from hospital records:\n{{context}}\n\n"
        "Question: {{question}}\n\n"
        "Answer (based only on context, brief and clear):",
        input_variables=["context", "question"],
    )

    retriever = vs.as_retriever(
        search_kwargs={"k": TOP_K_RETRIEVAL},
    )

    _qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    return _qa_chain


def query(
    question: str,
    chat_history: Optional[List[dict]] = None,
) -> str:
    """
    Answer user question using RAG.
    Refuses medical advice. Returns LAURA's response.
    """
    q = (question or "").strip()
    if not q:
        return NO_ANSWER_FALLBACK

    # Strict: refuse medical advice before any RAG
    if _is_medical_advice_query(q):
        return MEDICAL_REFUSAL

    # Enrich with recent context for follow-ups
    enriched_query = q
    if chat_history:
        recent = " ".join(
            m.get("content", "")[:100]
            for m in chat_history[-4:]
            if isinstance(m.get("content"), str)
        )
        if recent:
            enriched_query = f"Recent context: {recent}\n\nCurrent question: {q}"

    chain = get_qa_chain()
    result = chain.invoke({"query": enriched_query})

    answer = result.get("result", "")
    sources = result.get("source_documents", [])

    if not sources or not answer or "couldn't find" in answer.lower():
        return NO_ANSWER_FALLBACK

    return answer
