from typing import List

def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    chunks = []
    start = 0
    previous_start = start
    while start<len(text):
        end = start + chunk_size
        if end<len(text):
            last_space = text.rfind('', start, end)
            if last_space != -1:
                end = last_space
        if end >= len(text):
            chunks.append(text[start:])
            break        
        new_chunk = text[start:end]
        chunks.append(new_chunk)
        start = end - overlap
        if start <= previous_start:
            start = end
    return chunks

