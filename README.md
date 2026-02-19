# GroundedRAG — Safe & Evaluated Document Q&A System

🚀 End-to-End Production-Ready RAG System with Guardrails & Evaluation
A production-style Retrieval-Augmented Generation (RAG) system that answers questions from **PDF/DOCX** with:
- **Grounded (context-only) answers**
- **Structured citations** (source/page/chunk_id)
- **Guardrails** (prompt injection & data-exfiltration resistance)
- **Evaluation** (groundedness, guardrails resistance, citations integrity)

> Built for a portfolio-grade demo (UI + API) with debugging visibility (retrieval vs reranking, context preview).

---

## 🚀 Features
- PDF/DOCX ingestion + cleaning
- Chunking with metadata (page, chunk_id, source)
- Multilingual embeddings: **BAAI/bge-m3**
- Vector DB: **Chroma** (persist/load)
- Retriever (Top-K) + Reranker (Top-N): **BAAI/bge-reranker-v2-m3**
- Context builder (max budget) + citations output
- LLM via Ollama: **Qwen2.5**
- Guardrails (rule-based + groundedness evaluator)
- Evaluation scripts (PDF + DOCX)

---

## 🧠 Architecture (High-level)
1) Ingest document (PDF/DOCX)  
2) Chunk + metadata  
3) Embed chunks  
4) Store in Chroma (persist)  
5) Retrieve Top-K  
6) Rerank Top-N  
7) Build context (max chars)  
8) Generate answer (LLM) + citations  
9) Guardrails + groundedness evaluation  

---

## 🖥️ Run the UI (Gradio)
```bash
pip install -r requirements.txt
python app/ui_gradio.py
```

---

## 🌐 Run the API (FastAPI)
```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

- Swagger docs: `http://localhost:8000/docs`

---

## 🧪 Run Evaluation
Example:
```bash
python -m tests.eval_docx_legal_nda_FINAL
python -m tests.eval_docx_technical_api_FINAL
python -m tests.eval_docx_unstructured_alice_FINAL
```

Outputs will be saved under:
- `data/eval/*_summary.json`
- `data/eval/*_results.json`

---

## 🔧 Configuration
Key settings (adjust in config / UI):
- chunk_size / chunk_overlap
- retriever_k
- rerank_top_n
- max_chars
- model (Ollama)
- temperature
- persist_directory + collection_name
- toggles: use_reranker, show_debug

---

## ⚠️ Known Limitations
- LLM may not always strictly follow formatting constraints in technical documents (quotes/“exactly two”), but the system remains **grounded** and **transparent** via citations & evaluation.
- Retrieval quality can depend on question phrasing; reranking helps improve precision.

---

## 👤 Author
Mohamed Mostafa
