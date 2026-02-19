from pipelines.ingestion import read, chunks_pages
from pipelines.vectorstore import build_embedder, build_chroma, load_chroma
from core.config import DEFAULT_PERSIST_DIR, DEFAULT_COLLECTION_NAME

FILE = "DLI-RAG-Slides.pdf"

pages, n = read(FILE)
chunks = chunks_pages(pages, source_name=FILE, size=800, overlap=120)

embedder = build_embedder()

db = build_chroma(chunks, embedder, persist_dir=DEFAULT_PERSIST_DIR, collection_name=DEFAULT_COLLECTION_NAME)
print("built ok")

db2 = load_chroma(embedder, persist_dir=DEFAULT_PERSIST_DIR, collection_name=DEFAULT_COLLECTION_NAME)
print("loaded ok")
