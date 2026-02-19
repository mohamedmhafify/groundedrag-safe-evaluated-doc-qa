from pipelines.vectorstore import build_embedder, load_chroma, retrieve_candidates
from pipelines.reranker import rerank_docs
from core.config import DEFAULT_PERSIST_DIR, DEFAULT_COLLECTION_NAME

embedder = build_embedder()
db = load_chroma(embedder, persist_dir=DEFAULT_PERSIST_DIR, collection_name=DEFAULT_COLLECTION_NAME)

q = "How does RAG work?"
docs = retrieve_candidates(db, q, k=10)
ranked = rerank_docs(q, docs, top_n=4)

print("ranked_n:", len(ranked))
print("top1 score:", ranked[0][0])
print("top1 meta:", ranked[0][1].metadata)
