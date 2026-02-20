"""
Build FAISS vector store from hospital documents.
Run once before starting the backend: python scripts/build_embeddings.py
"""
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Paths
HOSPITAL_DATA = PROJECT_ROOT / "hospital_data"
FAISS_INDEX = PROJECT_ROOT / "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_documents():
    """Load all .txt, .pdf, .docx from hospital_data."""
    documents = []

    # Text files
    txt_loader = DirectoryLoader(
        str(HOSPITAL_DATA),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents.extend(txt_loader.load())

    # PDFs (if any)
    pdf_path = HOSPITAL_DATA / "*.pdf"
    if list(HOSPITAL_DATA.glob("*.pdf")):
        pdf_loader = DirectoryLoader(
            str(HOSPITAL_DATA),
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
        )
        documents.extend(pdf_loader.load())

    # DOCX (if any)
    if list(HOSPITAL_DATA.glob("*.docx")):
        docx_loader = DirectoryLoader(
            str(HOSPITAL_DATA),
            glob="**/*.docx",
            loader_cls=Docx2txtLoader,
        )
        documents.extend(docx_loader.load())

    return documents


def main():
    print("=" * 50)
    print("LAURA - Building FAISS Vector Store")
    print("=" * 50)

    print("\n[1/4] Loading hospital documents...")
    docs = load_documents()
    print(f"      Loaded {len(docs)} documents.")

    if not docs:
        print("ERROR: No documents found in hospital_data/")
        sys.exit(1)

    print("\n[2/4] Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"      Created {len(chunks)} chunks.")

    print("\n[3/4] Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(chunks, embeddings)

    print("\n[4/4] Saving FAISS index...")
    FAISS_INDEX.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(FAISS_INDEX))
    print(f"      Saved to {FAISS_INDEX}")

    print("\n" + "=" * 50)
    print("Done. You can now start the backend.")
    print("=" * 50)


if __name__ == "__main__":
    main()
