from FlagEmbedding import FlagReranker

reranker = FlagReranker(
    "BAAI/bge-reranker-v2-m3",
    use_fp16=True
) # fp16 علشان نقلل استهلاك الرام و نسرع


def rerank_docs(query, docs, top_n=4):
    # ياخد سؤال و docs جاية من chroma و يرجع top_n بعد الترتيب

    if not docs:
        return []

    pairs = [[query, d.page_content] for d in docs]
    scores = reranker.compute_score(pairs)

    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return ranked[: int(top_n)]
