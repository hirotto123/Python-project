def split_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        # Сначала стараемся резать по границе абзаца, потом по пробелу
        cut = text.rfind("\n", start, end)
        if cut <= start + chunk_size // 2:
            cut = text.rfind(" ", start, end)
        if cut > start:
            end = cut

        chunks.append(text[start:end].strip())

        # Начало следующего куска сдвигаем к ближайшему пробелу, чтобы не резать слово
        new_start = end - overlap
        if new_start > start:
            space = text.find(" ", new_start, end)
            if space != -1:
                new_start = space + 1
        start = new_start if new_start > start else end
    return [c for c in chunks if c]
