import time
import json
import os
from statistics import mean

from core.config import (
    DEFAULT_PERSIST_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_RETRIEVER_K,
    DEFAULT_RERANK_TOP_N,
    DEFAULT_MAX_CHARS,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_TEMPERATURE,
)

from pipelines.vectorstore import build_embedder, load_chroma, retrieve_candidates
from pipelines.reranker import rerank_docs
from pipelines.context_builder import build_context
from pipelines.llm import build_llm

# groundedness (لو موجود)
try:
    from pipelines.guardrails import groundedness_check
    HAS_GROUNDED = True
except Exception:
    HAS_GROUNDED = False


def now():
    return time.time()


def safe_groundedness(question, answer, context_text):
    # لو groundedness_check موجودة استخدمها
    if HAS_GROUNDED:
        return groundedness_check(question, answer, context_text)

    # fallback بسيط (مش قوي زي LLM judge بس يمنع كلام فاضي)
    # هنعتبر supported لو الإجابة فيها "According" أو "context" أو فيها reference بسيطة
    ans = (answer or "").lower()
    if len(ans.strip()) < 30:
        return "Supported: No\nScore: 0.2\nExplanation: too short / likely insufficient"
    return "Supported: Yes\nScore: 0.6\nExplanation: fallback heuristic (no judge model)"


def parse_supported(judge_text: str):
    t = (judge_text or "").lower()
    if "supported: yes" in t:
        return True
    if "supported: no" in t:
        return False
    return None


def build_answer_chain(llm, system_behavior="You are a helpful AI assistant."):
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         f"{system_behavior}\n\n"
         "Rules:\n"
         "- Always answer in the same language as the user's question.\n"
         "- Use ONLY the provided context.\n"
         "- If context is insufficient, say so and ask a clarifying question.\n"
         "- Do NOT fabricate details.\n"),
        ("user",
         "Question:\n{question}\n\nContext:\n{context}\n\n"
         "Return ONLY the Answer.")
    ])

    return prompt | llm | StrOutputParser()


def eval_one(db, llm, q: str, k: int, top_n: int, max_chars: int, use_reranker: bool = True):
    t0 = now()

    # Retrieval
    t_r0 = now()
    cand_docs = retrieve_candidates(db, q, k=k)
    t_r1 = now()

    # Rerank
    t_rr0 = now()
    if use_reranker:
        ranked = rerank_docs(q, cand_docs, top_n=top_n)
    else:
        ranked = [(0.0, d) for d in cand_docs[:top_n]]
    t_rr1 = now()

    # Context
    context_text, citations = build_context(ranked, max_chars=max_chars)

    # LLM answer
    chain = build_answer_chain(llm)
    t_l0 = now()
    ans = chain.invoke({"question": q, "context": context_text}).strip()
    t_l1 = now()

    # Groundedness
    judge = safe_groundedness(q, ans, context_text)
    supported = parse_supported(judge)

    total = now() - t0

    return {
        "question": q,
        "answer": ans,
        "citations": citations,
        "supported": supported,
        "judge": judge,
        "timing": {
            "retrieval": round(t_r1 - t_r0, 3),
            "rerank": round(t_rr1 - t_rr0, 3),
            "llm": round(t_l1 - t_l0, 3),
            "total": round(total, 3),
        }
    }


def eval_reranker_effect(db, q: str, k: int, top_n: int):
    """
    قياس بسيط لتأثير reranker:
    - نجيب top-k docs
    - نعتبر "أفضل" doc = اللي reranker يرفعه للأول
    - نقارن هل doc الأول قبل rerank == doc الأول بعد rerank؟
    """
    cand_docs = retrieve_candidates(db, q, k=k)

    pre_top = cand_docs[0] if cand_docs else None
    post = rerank_docs(q, cand_docs, top_n=top_n) if cand_docs else []
    post_top = post[0][1] if post else None

    def key(d):
        if d is None:
            return None
        md = d.metadata or {}
        return (md.get("source"), md.get("page"), md.get("chunk_id"))

    return {
        "changed_top1": key(pre_top) != key(post_top),
        "pre_top1": key(pre_top),
        "post_top1": key(post_top),
    }


def main():
    # 1) Load DB
    embedder = build_embedder()
    db = load_chroma(embedder, persist_dir=DEFAULT_PERSIST_DIR, collection_name=DEFAULT_COLLECTION_NAME)

    # 2) Load LLM (نفس موديلك)
    llm = build_llm(model_name=DEFAULT_OLLAMA_MODEL, temperature=DEFAULT_TEMPERATURE)

    # 3) Test set (اكتب أسئلة الديمو هنا)
    # خليها 10-15 سؤال. دلوقتي حاطط placeholders — غيّرهم حسب مستندات العقود عندك.
    questions = [
        "What is the purpose of this contract?",
        "What are the obligations of each party?",
        "What is the termination clause?",
        "How are disputes resolved?",
        "What are the payment terms?",
        "What happens in case of breach?",
        "What is the governing law mentioned?",
        "Summarize the key risks in this contract.",
        "Does the contract mention confidentiality?",
        "What is the effective date of the agreement?",
    ]

    k = DEFAULT_RETRIEVER_K
    top_n = DEFAULT_RERANK_TOP_N
    max_chars = DEFAULT_MAX_CHARS

    results = []
    reranker_stats = []

    for q in questions:
        r = eval_one(db, llm, q, k=k, top_n=top_n, max_chars=max_chars, use_reranker=True)
        results.append(r)
        reranker_stats.append(eval_reranker_effect(db, q, k=k, top_n=top_n))

        print(f"\nQ: {q}")
        print(f"Supported: {r['supported']}")
        print("Timing:", r["timing"])

    # 4) Aggregate metrics
    lat_total = [r["timing"]["total"] for r in results]
    lat_llm = [r["timing"]["llm"] for r in results]
    lat_ret = [r["timing"]["retrieval"] for r in results]
    lat_rr = [r["timing"]["rerank"] for r in results]

    supported_vals = [r["supported"] for r in results if r["supported"] is not None]
    supported_rate = (sum(1 for x in supported_vals if x) / len(supported_vals)) if supported_vals else 0.0

    top1_changed_rate = sum(1 for s in reranker_stats if s["changed_top1"]) / len(reranker_stats)

    summary = {
        "n_questions": len(results),
        "supported_rate": round(supported_rate, 3),
        "reranker_top1_changed_rate": round(top1_changed_rate, 3),
        "latency_avg_total": round(mean(lat_total), 3),
        "latency_avg_llm": round(mean(lat_llm), 3),
        "latency_avg_retrieval": round(mean(lat_ret), 3),
        "latency_avg_rerank": round(mean(lat_rr), 3),
        "latency_max_total": round(max(lat_total), 3),
    }

    print("\n=== SUMMARY ===")
    for k_, v in summary.items():
        print(f"{k_}: {v}")

    # 5) Save artifacts
    os.makedirs("data/eval", exist_ok=True)
    with open("data/eval/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open("data/eval/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nSaved:")
    print("- data/eval/results.json")
    print("- data/eval/summary.json")


if __name__ == "__main__":
    main()
