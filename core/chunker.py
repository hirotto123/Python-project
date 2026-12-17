def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break
        last_space = text.rfind(" ", start, end)
        if last_space > start:
            end = last_space
        chunks.append(text[start:end])
        new_start = end - overlap
        start = new_start if new_start > start else end
    return chunks
