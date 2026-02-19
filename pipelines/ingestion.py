# للتعامل مع ملفات PDF
import fitz
import os

# للتعامل مع ملفات Docx
from docx import Document

# Chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter


def read_pdf(file_path):
    doc = fitz.open(file_path)
    pages = []

    for i, page in enumerate(doc):
        page_text_1 = page.get_text("text") or ""  # استخراج النص أو ""
        page_text_2 = page_text_1.replace("\u00a0", " ")
        page_text = " ".join(page_text_2.split())

        if page_text.strip():
            pages.append({"page": i + 1, "text": page_text})

    doc.close()
    return pages


def read_doc(file_path):
    d = Document(file_path)
    paragraphs = [p.text for p in d.paragraphs if p.text and p.text.strip()]
    text = "\n".join(paragraphs)

    text = text.replace("\u00a0", " ")
    text = " ".join(text.split())

    return [{"page": None, "text": text}]


def read(file_path):
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        pages = read_pdf(file_path)
    elif ext == ".docx":
        pages = read_doc(file_path)
    else:
        raise ValueError("Unsupported file type. Only PDF / Docx.")

    # n هنا = عدد الصفحات اللي فيها نص (مش عدد صفحات PDF الفعلية)
    return pages, len(pages)


def chunks_pages(pages, source_name, size=1000, overlap=150):
    source_name = os.path.basename(source_name)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ".", ";", ",", " ", ""]
    )

    chunks = []
    chunk_id = 0

    for p in pages:
        page_num = p["page"]
        text = p["text"]

        pieces = splitter.split_text(text)
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            chunk_id += 1
            chunks.append({
                "text": piece,
                "metadata": {
                    "source": source_name,
                    "page": page_num,
                    "chunk_id": chunk_id
                }
            })

    return chunks
