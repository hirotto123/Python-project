from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def parse_docx(path: Path) -> list[dict]:
    doc = Document(path)
    parts = []

    # Идём по телу документа по порядку: абзацы и таблицы в том месте, где они стоят
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            text = Paragraph(child, doc).text.strip()
            if text:
                parts.append(text)
        elif child.tag.endswith("}tbl"):
            for row in Table(child, doc).rows:
                # dict.fromkeys убирает дубли от объединённых ячеек
                cells = dict.fromkeys(
                    c.text.strip() for c in row.cells if c.text.strip()
                )
                if cells:
                    parts.append(" | ".join(cells))

    text = "\n".join(parts)
    if not text:
        return []
    return [{"text": text, "metadata": {"source": path.name, "page": 1}}]
