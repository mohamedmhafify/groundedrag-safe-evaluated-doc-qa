# Helpers بسيطة مشتركة

def key_from_md(md: dict) -> str:
    return f"{md.get('source')}|p={md.get('page')}|c={md.get('chunk_id')}"
