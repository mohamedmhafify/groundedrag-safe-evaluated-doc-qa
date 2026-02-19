import time
import gradio as gr

from core.config import (
    DEFAULT_PERSIST_DIR, DEFAULT_COLLECTION_NAME,
    DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP,
    DEFAULT_RETRIEVER_K, DEFAULT_RERANK_TOP_N,
    DEFAULT_MAX_CHARS, DEFAULT_OLLAMA_MODEL, DEFAULT_TEMPERATURE
)

from core.utils import key_from_md

from pipelines.ingestion import read, chunks_pages
from pipelines.vectorstore import build_embedder, build_chroma, load_chroma, retrieve_candidates
from pipelines.reranker import rerank_docs
from pipelines.context_builder import build_context
from pipelines.llm import build_llm
from pipelines.memory import state, update_memory, format_recent

# ✅ NEW: Guardrails + Groundedness (مثل Q&A_notebook)
from pipelines.guardrails import guardrails_check, groundedness_check

from langchain_core.prompts import ChatPromptTemplate


def default_runtime():
    return {
        "db": None,
        "last_context": "",
        "last_citations": [],
        "last_chunks_map": {},
        "index_info": "",
        # optional: keep last groundedness result for debugging
        "last_groundedness": ""
    }


def format_sources_for_view(citations):
    rows = []
    for i, c in enumerate(citations, 1):
        rows.append([i, c.get("source"), c.get("page"), c.get("chunk_id"), round(float(c.get("score", 0.0)), 4)])
    return rows


def on_build_index(file_obj, persist_dir, collection_name, chunk_size, chunk_overlap, runtime, progress=gr.Progress()):
    if file_obj is None:
        return "❌ Upload PDF/DOCX first.", runtime

    progress(0.1, desc="Reading & cleaning")
    pages, n = read(file_obj.name)

    progress(0.3, desc="Chunking")
    chunks_list = chunks_pages(
        pages,
        source_name=file_obj.name,
        size=int(chunk_size),
        overlap=int(chunk_overlap)
    )

    progress(0.6, desc="Embedding + Indexing (Chroma)")
    embedder = build_embedder()
    db = build_chroma(
        chunks_list,
        embedder,
        persist_dir=persist_dir,
        collection_name=collection_name
    )

    progress(1.0, desc="Done ✅")

    runtime["db"] = db
    runtime["index_info"] = (
        f"✅ Index built\n"
        f"- file: {file_obj.name}\n"
        f"- pages/docs(with text): {n}\n"
        f"- chunks: {len(chunks_list)}\n"
        f"- persist_dir: {persist_dir}\n"
        f"- collection: {collection_name}\n"
    )
    return runtime["index_info"], runtime


def on_load_index(persist_dir, collection_name, runtime):
    embedder = build_embedder()
    db = load_chroma(embedder, persist_dir=persist_dir, collection_name=collection_name)
    runtime["db"] = db
    msg = f"✅ Index loaded from:\n- {persist_dir}\n- collection: {collection_name}"
    runtime["index_info"] = msg
    return msg, runtime


def on_debug(query, retriever_k, rerank_top_n, max_chars, use_reranker, runtime):
    db = runtime.get("db")
    if db is None:
        return [], [], "", [], "❌ Build/Load index first.", runtime

    cand_docs = retrieve_candidates(db, query, k=int(retriever_k))

    pre_rows = []
    for i, d in enumerate(cand_docs, 1):
        md = d.metadata
        pre_rows.append([i, md.get("page"), md.get("chunk_id"), md.get("source"), d.page_content[:180]])

    if use_reranker:
        ranked = rerank_docs(query, cand_docs, top_n=int(rerank_top_n))
        post_rows = []
        chunks_map = {}
        for i, (score, d) in enumerate(ranked, 1):
            md = d.metadata
            post_rows.append([i, float(score), md.get("page"), md.get("chunk_id"), md.get("source"), d.page_content[:180]])
            chunks_map[key_from_md(md)] = d.page_content
    else:
        ranked = [(0.0, d) for d in cand_docs[:int(rerank_top_n)]]
        post_rows = []
        chunks_map = {}
        for i, (_, d) in enumerate(ranked, 1):
            md = d.metadata
            post_rows.append([i, 0.0, md.get("page"), md.get("chunk_id"), md.get("source"), d.page_content[:180]])
            chunks_map[key_from_md(md)] = d.page_content

    context_text, citations = build_context(ranked, max_chars=int(max_chars))
    citations_rows = format_sources_for_view(citations)

    runtime["last_context"] = context_text
    runtime["last_citations"] = citations
    runtime["last_chunks_map"] = chunks_map

    return pre_rows, post_rows, context_text, citations_rows, "✅ Debug ready.", runtime


def on_pick_source(source_key, runtime):
    txt = runtime.get("last_chunks_map", {}).get(source_key, "")
    if not txt:
        return "No chunk selected."
    return txt


def _prompt_messages(s_p, question, context_text):
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         f"{s_p}\n\n"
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
         "2) Sources (page, chunk_id)\n"
         )
    ])

    msgs = prompt.format_messages(
        question=question,
        context=context_text,
        summary=state["summary"],
        recent=format_recent(state),
    )
    return msgs


def on_ask(
    message, s_p, llm_model, temperature,
    retriever_k, rerank_top_n, max_chars, use_reranker,
    enable_guardrails, enable_groundedness,
    chat_history, runtime
):
    # علشان تكتب عادي بدون "" وبدون errors
    if message is None:
        message = ""
    message = message.strip()
    if not message:
        yield chat_history or [], [], "❌ اكتب رسالة الأول", runtime
        return

    db = runtime.get("db")
    if db is None:
        yield chat_history or [], [], "❌ Build/Load index first.", runtime
        return

    if chat_history is None:
        chat_history = []

    try:
        # Gradio 6.x messages format
        chat_history.append({"role": "user", "content": message})

        # ✅ Guardrails before doing anything expensive
        if enable_guardrails:
            g = guardrails_check(message)
            if not g.get("ok", True):
                chat_history.append({
                    "role": "assistant",
                    "content": f"❌ Guardrails blocked.\nReason: {g.get('reason', '')}"
                })
                yield chat_history, [], "❌ Blocked by guardrails", runtime
                return

        # Retrieval
        cand_docs = retrieve_candidates(db, message, k=int(retriever_k))

        # Rerank
        if use_reranker:
            ranked = rerank_docs(message, cand_docs, top_n=int(rerank_top_n))
        else:
            ranked = [(0.0, d) for d in cand_docs[:int(rerank_top_n)]]

        # Context + citations
        context_text, citations = build_context(ranked, max_chars=int(max_chars))
        citations_rows = format_sources_for_view(citations)

        # Update runtime for viewers
        runtime["last_context"] = context_text
        runtime["last_citations"] = citations

        chunks_map = {}
        for score, d in ranked:
            chunks_map[key_from_md(d.metadata)] = d.page_content
        runtime["last_chunks_map"] = chunks_map

        # LLM
        llm = build_llm(model_name=llm_model, temperature=float(temperature))

        # assistant placeholder
        assistant_index = len(chat_history)
        chat_history.append({"role": "assistant", "content": ""})

        msgs = _prompt_messages(s_p, message, context_text)

        # STREAMING
        t0 = time.time()
        partial = ""

        yield chat_history, citations_rows, "⏳ ...", runtime

        for chunk in llm.stream(msgs):
            if getattr(chunk, "content", None):
                partial += chunk.content
                chat_history[assistant_index]["content"] = partial
                yield chat_history, citations_rows, f"⏳ {time.time()-t0:.1f}s", runtime

        dt = time.time() - t0
        final_text = partial.strip()

        # ✅ Groundedness check (slow) - نفس روح Q&A_notebook
        if enable_groundedness:
            eval_text = groundedness_check(message, final_text, context_text)
            runtime["last_groundedness"] = eval_text

            if "Supported: Yes" in eval_text:
                final_text += "\n\n✅ Groundedness: Supported by context."
                status_tail = " | grounded: YES"
            elif "Supported: No" in eval_text:
                final_text += "\n\n⚠️ Groundedness: NOT fully supported by context."
                status_tail = " | grounded: NO"
            else:
                status_tail = " | grounded: ?"
        else:
            runtime["last_groundedness"] = ""
            status_tail = ""

        chat_history[assistant_index]["content"] = final_text + f"\n\n⏱ {dt:.2f}s"

        # Update memory after final
        update_memory(state, message, final_text, keep_last=8)

        yield chat_history, citations_rows, "✅" + status_tail, runtime

    except Exception as e:
        err = f"❌ Error: {type(e).__name__}: {e}"
        yield chat_history or [], [], err, runtime


def refresh_memory():
    recent = "\n".join([f"{r}: {m}" for r, m in state["recent"]]) if state["recent"] else ""
    return state["summary"], recent


def clear_memory():
    state["summary"] = ""
    state["recent"] = []
    return "✅ Memory cleared.", "", ""


with gr.Blocks(title="RAG Assistant (Debuggable)") as demo:
    runtime = gr.State(default_runtime())

    gr.Markdown("# Debuggable RAG Assistant — Portfolio UI (Gradio)")

    with gr.Tab("1) Ingestion & Index"):
        file_in = gr.File(label="Upload PDF/DOCX", file_types=[".pdf", ".docx"])
        persist_dir = gr.Textbox(value=DEFAULT_PERSIST_DIR, label="persist_directory")
        collection_name = gr.Textbox(value=DEFAULT_COLLECTION_NAME, label="collection_name")
        chunk_size = gr.Slider(200, 2000, value=DEFAULT_CHUNK_SIZE, step=50, label="chunk_size")
        chunk_overlap = gr.Slider(0, 400, value=DEFAULT_CHUNK_OVERLAP, step=10, label="chunk_overlap")
        build_btn = gr.Button("Process / Build Index", variant="primary")
        load_btn = gr.Button("Load Existing Index")
        build_status = gr.Textbox(label="Status", lines=8)

        build_btn.click(on_build_index, [file_in, persist_dir, collection_name, chunk_size, chunk_overlap, runtime], [build_status, runtime])
        load_btn.click(on_load_index, [persist_dir, collection_name, runtime], [build_status, runtime])

    with gr.Tab("2) Chat"):
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Chat", height=420)
                msg = gr.Textbox(label="Message")
                ask_btn = gr.Button("Ask", variant="primary")
            with gr.Column(scale=2):
                sources_tbl = gr.Dataframe(headers=["#", "source", "page", "chunk_id", "score"], interactive=False, label="Citations")
                source_key = gr.Dropdown(label="Select (source|page|chunk)", choices=[], value=None)
                source_text = gr.Textbox(lines=10, label="Chunk text", interactive=False)

        with gr.Accordion("Settings (quick)", open=False):
            s_p = gr.Textbox(value="You are a helpful AI assistant.", label="System behavior (s_p)")
            llm_model = gr.Textbox(value=DEFAULT_OLLAMA_MODEL, label="Ollama model")
            temperature = gr.Slider(0.0, 1.0, value=DEFAULT_TEMPERATURE, step=0.05, label="temperature")

            retriever_k = gr.Slider(1, 30, value=DEFAULT_RETRIEVER_K, step=1, label="retriever_k")
            rerank_top_n = gr.Slider(1, 10, value=DEFAULT_RERANK_TOP_N, step=1, label="rerank_top_n")
            max_chars = gr.Slider(500, 6000, value=DEFAULT_MAX_CHARS, step=100, label="max_chars")
            use_reranker = gr.Checkbox(value=True, label="use reranker")

            # ✅ NEW toggles
            enable_guardrails = gr.Checkbox(value=True, label="enable guardrails")
            enable_groundedness = gr.Checkbox(value=True, label="run groundedness check (slow)")

        chat_status = gr.Textbox(label="Status", lines=1)

        def update_source_dropdown(runtime):
            cites = runtime.get("last_citations", [])
            keys = []
            for c in cites:
                md = {"source": c.get("source"), "page": c.get("page"), "chunk_id": c.get("chunk_id")}
                keys.append(key_from_md(md))
            return gr.Dropdown(choices=keys, value=(keys[0] if keys else None))

        ask_btn.click(
            on_ask,
            inputs=[
                msg, s_p, llm_model, temperature,
                retriever_k, rerank_top_n, max_chars, use_reranker,
                enable_guardrails, enable_groundedness,
                chatbot, runtime
            ],
            outputs=[chatbot, sources_tbl, chat_status, runtime],
        ).then(update_source_dropdown, inputs=[runtime], outputs=[source_key])

        source_key.change(on_pick_source, inputs=[source_key, runtime], outputs=[source_text])

    with gr.Tab("3) Debug"):
        query = gr.Textbox(label="Query (debug)")
        retriever_k_dbg = gr.Slider(1, 30, value=DEFAULT_RETRIEVER_K, step=1, label="retriever_k")
        rerank_top_n_dbg = gr.Slider(1, 10, value=DEFAULT_RERANK_TOP_N, step=1, label="rerank_top_n")
        max_chars_dbg = gr.Slider(500, 6000, value=DEFAULT_MAX_CHARS, step=100, label="max_chars")
        use_reranker_dbg = gr.Checkbox(value=True, label="use reranker")
        debug_btn = gr.Button("Run Debug", variant="primary")
        debug_msg = gr.Textbox(label="Debug status")

        pre_tbl = gr.Dataframe(headers=["rank", "page", "chunk_id", "source", "snippet"], interactive=False, label="Top-k before rerank")
        post_tbl = gr.Dataframe(headers=["rank", "score", "page", "chunk_id", "source", "snippet"], interactive=False, label="Top-n after rerank")
        context_view = gr.Textbox(lines=14, label="Context sent to LLM")
        citations_view = gr.Dataframe(headers=["#", "source", "page", "chunk_id", "score"], interactive=False, label="Citations")

        debug_btn.click(
            on_debug,
            inputs=[query, retriever_k_dbg, rerank_top_n_dbg, max_chars_dbg, use_reranker_dbg, runtime],
            outputs=[pre_tbl, post_tbl, context_view, citations_view, debug_msg, runtime],
        )

    with gr.Tab("4) Memory"):
        mem_summary = gr.Textbox(lines=6, label="Summary", interactive=False)
        mem_recent = gr.Textbox(lines=12, label="Recent turns", interactive=False)
        refresh_btn = gr.Button("Refresh")
        clear_btn = gr.Button("Clear memory", variant="stop")
        mem_status = gr.Textbox(label="Status", lines=1)

        refresh_btn.click(refresh_memory, [], [mem_summary, mem_recent])
        clear_btn.click(clear_memory, [], [mem_status, mem_summary, mem_recent])

if __name__ == "__main__":
    demo.launch()
