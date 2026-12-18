import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
# Порог релевантности (косинусное расстояние). Меньше = строже. Подбор: python -m tools.check_relevance
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.25"))
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
