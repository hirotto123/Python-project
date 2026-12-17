from functools import lru_cache
from pathlib import Path

import easyocr
import torch


@lru_cache(maxsize=1)
def get_reader() -> easyocr.Reader:
    # Модель грузится один раз, при первом обращении к OCR.
    # При первом запуске скачаются модели распознавания (ru + en).
    print("Загрузка OCR-модели (первый раз долго)...")
    return easyocr.Reader(["ru", "en"], gpu=torch.cuda.is_available())


def ocr_image(image) -> str:
    """image: путь к файлу или байты картинки (PNG/JPEG)."""
    if isinstance(image, Path):
        image = str(image)
    lines = get_reader().readtext(image, detail=0, paragraph=True)
    return "\n".join(lines).strip()


def parse_image(path: Path) -> list[dict]:
    text = ocr_image(path)
    if not text:
        return []
    return [{"text": text, "metadata": {"source": path.name, "page": 1, "ocr": True}}]
