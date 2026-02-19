import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from pydantic import BaseModel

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
from pipelines.memory import state, update_memory, format_recent

# لو عندك guardrails في pipelines/guardrails.py
# لازم يكون فيها guardrails_check() و groundedness_check()
try:
    from pipelines.guardrails import guardrails_check, groundedness_check
    HAS_EVAL = True
except Exception:
    HAS_EVAL = False


app = FastAPI(title="GroundedRAG API", version="1.0")

# هنحمل DB مرة واحدة عند startup
RUNTIME: Dict[str, Any] = {
    "db": None,
    "embedder": None
}


class ChatRequest(BaseModel):
    question: str
    persist_dir: str = DEFAULT_PERSIST_DIR
    collection_name: str = DEFAULT_COLLECTION_NAME
    retriever_k: int = DEFAULT_RETRIEVER_K
    rerank_top_n: int = DEFAULT_RERANK_TOP_N
    max_chars: int = DEFAULT_MAX_CHARS
    use_reranker: bool = True
    llm_model: str = DEFAULT_OLLAMA_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    system_behavior: str = "You are a helpful AI assistant."


class Citation(BaseModel):
    source: Optional[str] = None
    page: Optional[int] = None
    chunk_id: Optional[int] = None
    score: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation]
    latency_sec: float
    evaluation: Optional[str] = None


@app.on_event("startup")
def startup():
    # تحميل embedder + chroma مرة واحدة (افتراضي)
    embedder = build_embedder()
    db = load_chroma(embedder, persist_dir=DEFAULT_PERSIST_DIR, collection_name=DEFAULT_COLLECTION_NAME)
    RUNTIME["embedder"] = embedder
    RUNTIME["db"] = db


@app.get("/health")
def health():
    ok = RUNTIME.get("db") is not None
    return {"ok": ok}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    t0 = time.time()

    question = (req.question or "").strip()
    if not question:
        return ChatResponse(
            answer="❌ Empty question.",
            citations=[],
            latency_sec=0.0,
            evaluation=None
        )

    # لو المستخدم غيّر persist/collection في الطلب: نعمل load
    # (بس ده بيعمل I/O، استخدمه لو محتاج)
    if (req.persist_dir != DEFAULT_PERSIST_DIR) or (req.collection_name != DEFAULT_COLLECTION_NAME):
        embedder = RUNTIME.get("embedder") or build_embedder()
        db = load_chroma(embedder, persist_dir=req.persist_dir, collection_name=req.collection_name)
    else:
        db = RUNTIME["db"]

    # 1) Guardrails (اختياري حسب وجود الملف)
    if HAS_EVAL:
        g = guardrails_check(question)
        if not g.get("ok", True):
            ans = (
                "❌ مش هقدر أنفّذ الطلب ده.\n"
                f"Reason: {g.get('reason','')}\n"
                "اكتب سؤالك بشكل طبيعي مرتبط بالمستندات."
            )
            update_memory(state, question, ans, keep_last=8)
            return ChatResponse(answer=ans, citations=[], latency_sec=round(time.time() - t0, 3))

    # 2) Retrieval
    cand_docs = retrieve_candidates(db, question, k=int(req.retriever_k))

    # 3) Rerank (اختياري)
    if req.use_reranker:
        ranked = rerank_docs(question, cand_docs, top_n=int(req.rerank_top_n))
    else:
        ranked = [(0.0, d) for d in cand_docs[:int(req.rerank_top_n)]]

    # 4) Context + citations
    context_text, citations = build_context(ranked, max_chars=int(req.max_chars))

    # 5) LLM answer
    llm = build_llm(model_name=req.llm_model, temperature=float(req.temperature))

    # نفس prompt rules بتاعتك (هنا بنبنيها inline علشان stability)
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         f"{req.system_behavior}\n\n"
         "Rules:\n"
         "- Always answer in the same language as the user's question.\n"
         "- Use ONLY the provided context.\n"
         "- If context is insufficient, say so and ask a clarifying question.\n"
         "- Do NOT fabricate details.\n\n"
         "Conversation summary:\n{summary}\n\n"
         "Recent turns:\n{recent}\n"),
        ("user",
         "Question:\n{question}\n\nContext:\n{context}\n\n"
         "Return:\n"
         "1) Answer\n"
         "2) Sources (page, chunk_id)\n")
    ])

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "question": question,
        "context": context_text,
        "summary": state["summary"],
        "recent": format_recent(state),
    }).strip()

    evaluation = None
    if HAS_EVAL:
        evaluation = groundedness_check(question, answer, context_text)

        # fallback لو مش grounded
        if "Supported: No" in evaluation:
            safe = (
                "⚠️ الـ context الحالي مش كافي إني أجاوب بثقة.\n"
                "ممكن توضح قصدك أكتر أو تشير لجزء محدد من المستند؟\n\n"
                "🧾 Evaluation:\n"
                f"{evaluation}"
            )
            update_memory(state, question, safe, keep_last=8)
            return ChatResponse(
                answer=safe,
                citations=[Citation(**c) for c in citations],
                latency_sec=round(time.time() - t0, 3),
                evaluation=evaluation
            )

    # تحديث الميموري
    update_memory(state, question, answer, keep_last=8)

    return ChatResponse(
        answer=answer,
        citations=[Citation(**c) for c in citations],
        latency_sec=round(time.time() - t0, 3),
        evaluation=evaluation
    )
