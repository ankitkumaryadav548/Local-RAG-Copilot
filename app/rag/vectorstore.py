
from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from app.core.config import get_settings

settings = get_settings()

_embeddings = None
_vectorstore = None

# Store ChromaDB data locally inside the project
CHROMA_DIR = Path("data/chroma_db")


def get_embeddings():
    global _embeddings

    if _embeddings is None:
        _embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url="http://localhost:11434"
        )

    return _embeddings


def get_vectorstore():
    global _vectorstore

    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name="company_it_kb",
            embedding_function=get_embeddings(),
            persist_directory=str(CHROMA_DIR)
        )

    return _vectorstore


def get_retriever():
    return get_vectorstore().as_retriever(
        search_kwargs={"k": settings.top_k}
    )


def add_documents(chunks):
    store = get_vectorstore()
    return store.add_documents(chunks)
