def build_context(ranked_docs, max_chars=3500):
    context_parts = []
    citations = []
    total = 0

    for score, d in ranked_docs:
        md = d.metadata
        page = md.get("page")
        chunk_id = md.get("chunk_id")
        source = md.get("source")

        snippet = d.page_content.strip()
        tag = f"[source={source} | page={page} | chunk={chunk_id}]"

        part = f"{tag}\n{snippet}"
        if total + len(part) > max_chars:
            break

        context_parts.append(part)
        citations.append({
            "source": source,
            "page": page,
            "chunk_id": chunk_id,
            "score": float(score)
        })
        total += len(part)

    context_text = "\n\n------\n\n".join(context_parts)
    return context_text, citations
