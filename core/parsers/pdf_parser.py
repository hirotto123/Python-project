from pathlib import Path

import pymupdf

from .ocr_parser import ocr_image

MIN_TEXT_LENGTH = 20  # меньше символов на странице = считаем её сканом
OCR_DPI = 200


def parse_pdf(path: Path, progress=None) -> list[dict]:
    pages = []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            used_ocr = False

            if len(text) < MIN_TEXT_LENGTH:
                # Нет текстового слоя: рендерим страницу в картинку и распознаём
                if progress is not None:
                    progress("ocr", number, doc.page_count)
                png = page.get_pixmap(dpi=OCR_DPI).tobytes("png")
                text = ocr_image(png)
                used_ocr = True
                print(f"  OCR: {path.name}, страница {number}")

            if text:
                metadata = {"source": path.name, "page": number}
                if used_ocr:
                    metadata["ocr"] = True
                pages.append({"text": text, "metadata": metadata})
    return pages
