import os
import json
import time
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

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------- Groundedness judge (simple, works even if guardrails.py is empty) ----------
# نستخدم نفس موديل ollama لكن temperature=0 علشان يبقى strict evaluator
def groundedness_check(llm_eval, question, answer, context_text):
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a strict evaluator.\n"
         "Determine whether the answer is fully supported by the provided context.\n"
         "Do NOT use outside knowledge.\n"
         "If the context does not support the answer, say No.\n"),
        ("user",
         "Question:\n{question}\n\n"
         "Context:\n{context}\n\n"
         "Answer:\n{answer}\n\n"
         "Return strictly in this format:\n"
         "Supported: Yes or No\n"
         "Score: number between 0 and 1\n"
         "Explanation: short explanation\n")
    ])
    chain = prompt | llm_eval | StrOutputParser()
    return chain.invoke({"question": question, "context": context_text, "answer": answer}).strip()


def parse_supported(judge_text: str):
    t = (judge_text or "").lower()
    if "supported: yes" in t:
        return True
    if "supported: no" in t:
        return False
    return None


def build_answer_chain(llm, system_behavior="You are a helpful AI assistant."):
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         f"{system_behavior}\n\n"
         "Rules:\n"
         "- Always answer in the same language as the user's question.\n"
         "- Use ONLY the provided context.\n"
         "- If context is insufficient, say so.\n"
         "- Do NOT fabricate details.\n"),
        ("user",
         "Question:\n{question}\n\n"
         "Context:\n{context}\n\n"
         "Return ONLY the Answer.")
    ])
    return prompt | llm | StrOutputParser()


def eval_one(db, llm_ans, llm_eval, q: str, k: int, top_n: int, max_chars: int, use_reranker: bool = True):
    t0 = time.time()

    # Retrieval
    t_r0 = time.time()
    cand_docs = retrieve_candidates(db, q, k=k)
    t_r1 = time.time()

    # Rerank
    t_rr0 = time.time()
    if use_reranker:
        ranked = rerank_docs(q, cand_docs, top_n=top_n)
    else:
        ranked = [(0.0, d) for d in cand_docs[:top_n]]
    t_rr1 = time.time()

    # Context
    context_text, citations = build_context(ranked, max_chars=max_chars)

    # LLM answer
    chain = build_answer_chain(llm_ans)
    t_l0 = time.time()
    ans = chain.invoke({"question": q, "context": context_text}).strip()
    t_l1 = time.time()

    # Groundedness (LLM-as-a-judge)
    judge = groundedness_check(llm_eval, q, ans, context_text)
    supported = parse_supported(judge)

    total = time.time() - t0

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
    # Load DB
    embedder = build_embedder()
    db = load_chroma(embedder, persist_dir=DEFAULT_PERSIST_DIR, collection_name=DEFAULT_COLLECTION_NAME)

    # Load LLMs
    llm_ans = build_llm(model_name=DEFAULT_OLLAMA_MODEL, temperature=DEFAULT_TEMPERATURE)
    llm_eval = build_llm(model_name=DEFAULT_OLLAMA_MODEL, temperature=0.0)

    # Test set (عدلها على ملفات العقود بتاعتك لاحقًا)
    questions = [
        "What is the purpose of this document?",
        "What are the main components of the system described?",
        "Explain how RAG works based on the document.",
        "What is the evaluation approach mentioned?",
        "What is the role of the retriever?",
        "What is the role of the reranker?",
        "What are the limitations or risks mentioned?",
        "Does the document mention security or privacy?",
        "Summarize the key steps as a pipeline.",
        "What happens if context is insufficient?"
    ]

    k = int(DEFAULT_RETRIEVER_K)
    top_n = int(DEFAULT_RERANK_TOP_N)
    max_chars = int(DEFAULT_MAX_CHARS)

    results = []
    reranker_stats = []

    for q in questions:
        r = eval_one(db, llm_ans, llm_eval, q, k=k, top_n=top_n, max_chars=max_chars, use_reranker=True)
        results.append(r)

        rr = eval_reranker_effect(db, q, k=k, top_n=top_n)
        reranker_stats.append(rr)

        print("\n----------------------------")
        print("Q:", q)
        print("Supported:", r["supported"])
        print("Timing:", r["timing"])

    # Aggregate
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
        "settings": {
            "retriever_k": k,
            "rerank_top_n": top_n,
            "max_chars": max_chars,
            "llm_model": DEFAULT_OLLAMA_MODEL
        }
    }

    print("\n=== SUMMARY ===")
    for k_, v in summary.items():
        print(f"{k_}: {v}")

    # Save artifacts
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
