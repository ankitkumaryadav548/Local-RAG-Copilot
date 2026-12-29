
from pathlib import Path

from app.core.config import get_settings
from app.services.ingestion import load_file, chunk_documents
from app.rag.vectorstore import add_documents

settings = get_settings()

# Read sample knowledge base folder
folder = Path(settings.sample_kb_dir)

if not folder.exists():
    raise FileNotFoundError(f"Knowledge base folder not found: {folder}")

files = [
    p for p in folder.iterdir()
    if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md", ".docx"}
]

if not files:
    raise RuntimeError(f"No supported documents found in {folder}")

# Load documents
all_docs = []

for path in files:
    print(f"Loading: {path.name}")
    all_docs.extend(load_file(path))

# Split documents into smaller chunks
chunks = chunk_documents(all_docs)

# Store chunks in local ChromaDB
ids = add_documents(chunks)

print("\nLocal ingestion completed!")
print(f"Files processed: {len(files)}")
print(f"Chunks created: {len(chunks)}")
print(f"Vectors stored in ChromaDB: {len(ids)}")
print(f"Database location: {Path('data/chroma_db').resolve()}")
