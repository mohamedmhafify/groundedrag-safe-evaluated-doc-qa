from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
try:
    from langchain_chroma import Chroma
except Exception:
    from langchain_community.vectorstores import Chroma



def build_embedder():
    # هنا بنرجع embedder بالموديل bge-m3 + normalize
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        encode_kwargs={"normalize_embeddings": True}
    )


def build_chroma(chunks_list, embedder, persist_dir="data/indices/chroma_contract", collection_name="contracts_v1"):
    # تحويل كل chunk الي document و معاها metadata
    docs = [
        Document(page_content=c["text"], metadata=c["metadata"])
        for c in chunks_list
    ]

    db = Chroma.from_documents(
        documents=docs,
        embedding=embedder,
        persist_directory=persist_dir,
        collection_name=collection_name
    )

    # في بعض النسخ db.persist() بقى deprecated، بس لو شغال عندك سيبه
    try:
        db.persist()
    except Exception:
        pass

    return db


def load_chroma(embedder, persist_dir="data/indices/chroma_contract", collection_name="contracts_v1"):
    db = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedder,
        collection_name=collection_name
    )
    return db


def retrieve_candidates(db, query, k=12):
    retriever = db.as_retriever(search_kwargs={"k": int(k)})
    docs = retriever.invoke(query)
    return docs
