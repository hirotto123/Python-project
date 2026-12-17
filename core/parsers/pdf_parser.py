from pathlib import Path

import pymupdf


def parse_pdf(path: Path) -> list[dict]:
    pages = []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            if text:
                pages.append(
                    {"text": text, "metadata": {"source": path.name, "page": number}}
                )
    return pages
