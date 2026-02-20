"""
Build ChromaDB index from hospital_data/*.txt
Run once: python build_index.py
"""
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

PROJECT_ROOT = Path(__file__).resolve().parent
HOSPITAL_DATA = PROJECT_ROOT / "hospital_data"
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION = "laura_hospital_kb"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50


def main():
    print("LAURA - Building ChromaDB index...")

    loader = DirectoryLoader(
        str(HOSPITAL_DATA),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()
    print(f"Loaded {len(docs)} documents.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        chunks,
        embeddings,
        collection_name=COLLECTION,
        persist_directory=str(CHROMA_PATH),
    )
    print(f"Saved to {CHROMA_PATH}")
    print("Done. Run: uvicorn app:app --reload")


if __name__ == "__main__":
    main()
