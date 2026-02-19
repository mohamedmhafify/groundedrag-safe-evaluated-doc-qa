from pipelines.ingestion import read, chunks_pages

FILE = "DLI-RAG-Slides.pdf"  # حط مسار ملف موجود عندك

pages, n = read(FILE)
print("pages_with_text:", n)
print("first_page:", pages[0]["page"], pages[0]["text"][:80])

chunks = chunks_pages(pages, source_name=FILE, size=1000, overlap=150)
print("total_chunks:", len(chunks))
print("first_chunk_meta:", chunks[0]["metadata"])
print("first_chunk_text:", chunks[0]["text"][:120])
