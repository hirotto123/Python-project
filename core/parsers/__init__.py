from pathlib import Path

from .text_parser import parse_text

PARSERS = {
    ".txt": parse_text,
    ".md": parse_text,
}


def supported_extensions() -> set[str]:
    return set(PARSERS)


def parse_file(path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    extension = path.suffix.lower()
    if extension not in PARSERS:
        raise ValueError(f"Формат {extension} не поддерживается")
    return PARSERS[extension](path)
