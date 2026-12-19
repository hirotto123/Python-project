import inspect
from pathlib import Path

from .docx_parser import parse_docx
from .ocr_parser import parse_image
from .pdf_parser import parse_pdf
from .text_parser import parse_text

PARSERS = {
    ".txt": parse_text,
    ".md": parse_text,
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".png": parse_image,
    ".jpg": parse_image,
    ".jpeg": parse_image,
}


def supported_extensions() -> set[str]:
    return set(PARSERS)


def parse_file(path, progress=None) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    extension = path.suffix.lower()
    if extension not in PARSERS:
        raise ValueError(f"Формат {extension} не поддерживается")
    parser = PARSERS[extension]
    # progress(stage, current, total) поддерживают только парсеры с таким параметром (PDF с OCR)
    if progress is not None and "progress" in inspect.signature(parser).parameters:
        return parser(path, progress=progress)
    return parser(path)
