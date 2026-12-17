import hashlib
import os
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.chunker import split_text
from core.embedder import Embedder
from core.generator import Generator
from core.parsers import parse_file, supported_extensions
from core.vectorstore import VectorStore

UPLOADS_DIR = Path(__file__).parent / "data" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
DEBUG = False

print("Инициализация системы...")
embedder = Embedder()  # загрузит модель эмбеддингов
vectorstore = VectorStore()  # подключится к ChromaDB
generator = Generator()  # загрузит Qwen
print("Система готова к работе!\n")


def index_text(text: str, source_name: str = "user_input"):
    chunks = split_text(text)
    embeddings = embedder.embed(chunks)
    metadata = [{"source": source_name, "type": "text"} for _ in chunks]
    vectorstore.add_documents(chunks, embeddings, metadata)
    print(f"Добавлено чанков: {len(chunks)}")


def get_file_hash(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def index_file(path) -> None:
    path = Path(path)
    try:
        file_hash = get_file_hash(path)
        if vectorstore.has_file(file_hash):
            print(f"Пропущен (уже в базе): {path.name}")
            return

        pages = parse_file(path)
        chunks, metadata = [], []
        for page in pages:
            for chunk in split_text(page["text"]):
                chunks.append(chunk)
                metadata.append(
                    {
                        **page["metadata"],
                        "file_hash": file_hash,
                        "type": path.suffix.lower().lstrip("."),
                    }
                )

        if not chunks:
            print(f"В файле нет текста: {path.name}")
            return

        embeddings = embedder.embed(chunks)
        vectorstore.add_documents(chunks, embeddings, metadata)
        print(f"Добавлен {path.name}: {len(chunks)} чанков")
    except Exception as e:  # noqa: BLE001
        print(f"Ошибка при обработке {path.name}: {e}")


def index_folder() -> None:
    files = [
        p
        for p in sorted(UPLOADS_DIR.rglob("*"))
        if p.is_file() and p.suffix.lower() in supported_extensions()
    ]
    if not files:
        print(f"В папке {UPLOADS_DIR} нет подходящих файлов")
        return
    for p in files:
        index_file(p)


def ask_question(question: str) -> str:
    query_embedding = embedder.embed_single(question)
    context_chunks = vectorstore.search(query_embedding, top_k=5)
    if not context_chunks:
        return "По вашему запросу информация не найдена"

    if DEBUG:
        for c in context_chunks:
            meta = c["metadata"]
            print(
                f"[{c['distance']:.3f}] {meta['source']} стр.{meta.get('page')}: {c['text'][:80]!r}"
            )

    return generator.generate_answer(question, context_chunks)


if __name__ == "__main__":
    print("=== ЛОКАЛЬНЫЙ ВТОРОЙ МОЗГ ===")
    print("Команды: 'add <текст>', 'ask <вопрос>', 'load <путь>', 'index', 'exit'\n")

    while True:
        user_input = input("Вы: ").strip()

        if user_input.lower() == "exit":
            break

        if user_input.startswith("add "):
            text_to_add = user_input[4:]
            index_text(text_to_add)

        elif user_input.startswith("ask "):
            question = user_input[4:]
            print("\nДумаю...")
            answer = ask_question(question)
            print(f"\nБот: {answer}\n")

        elif user_input.startswith("load "):
            index_file(user_input[5:].strip().strip('"'))

        elif user_input == "index":
            index_folder()

        else:
            print("Неизвестная команда. Используйте add, ask, load, index или exit.")
