from pipelines.vectorstore import build_embedder, load_chroma, retrieve_candidates
from pipelines.reranker import rerank_docs
from pipelines.context_builder import build_context
from core.config import DEFAULT_PERSIST_DIR, DEFAULT_COLLECTION_NAME

embedder = build_embedder()
db = load_chroma(embedder, persist_dir=DEFAULT_PERSIST_DIR, collection_name=DEFAULT_COLLECTION_NAME)

q = "How does RAG work?"
docs = retrieve_candidates(db, q, k=10)
ranked = rerank_docs(q, docs, top_n=4)

context_text, citations = build_context(ranked, max_chars=1200)

print("context_len:", len(context_text))
print("citations:", citations[:2])
print("context_preview:", context_text[:250])
