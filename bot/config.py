import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", encoding="utf-8-sig")

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()

# Порог релевантности (косинусное расстояние). Меньше = строже. Подбор: python -m tools.check_relevance
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.25"))

# Кому разрешено пользоваться ботом: Telegram id через запятую. Пусто = всем.
# Свой id можно узнать у бота командой /id.
ALLOWED_USERS = {
    x.strip()
    for x in os.getenv("ALLOWED_USERS", "").replace(";", ",").split(",")
    if x.strip()
}

UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
FEEDBACK_PATH = PROJECT_ROOT / "data" / "feedback.jsonl"
