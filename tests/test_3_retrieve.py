from pipelines.vectorstore import build_embedder, load_chroma, retrieve_candidates
from core.config import DEFAULT_PERSIST_DIR, DEFAULT_COLLECTION_NAME

embedder = build_embedder()
db = load_chroma(embedder, persist_dir=DEFAULT_PERSIST_DIR, collection_name=DEFAULT_COLLECTION_NAME)

q = "How does RAG work?"
docs = retrieve_candidates(db, q, k=8)

print("k:", len(docs))
print("top1 meta:", docs[0].metadata)
print("top1 sample:", docs[0].page_content[:150])
