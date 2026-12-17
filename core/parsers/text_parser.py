from pathlib import Path


def parse_text(path: Path) -> list[dict]:
    # Русские txt-файлы из Windows часто в cp1251, поэтому пробуем обе кодировки
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            text = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"Не удалось определить кодировку файла {path.name}")

    return [{"text": text, "metadata": {"source": path.name, "page": 1}}]
