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
MAX_SOURCES = 3  # сколько источников показывать под ответом
NO_ANSWER_MARKER = "нет ответа"  # фраза из системного промпта в generator.py
PAGE_TYPES = {"pdf"}  # у остальных форматов номер страницы ничего не значит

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


def list_documents() -> list[dict]:
    """Возвращает данные, а не печатает: тот же вызов потом пригодится боту."""
    return vectorstore.list_files()


def delete_document(name: str) -> int:
    """Удаляет документ из базы по имени. Возвращает число удалённых чанков."""
    return vectorstore.delete_file(name)


def collect_sources(chunks: list[dict]) -> list[dict]:
    """Уникальные источники из найденных чанков, в порядке релевантности."""
    sources, seen = [], set()
    for chunk in chunks:
        meta = chunk["metadata"]
        source = meta.get("source", "неизвестно")
        page = meta.get("page") if meta.get("type") in PAGE_TYPES else None
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        sources.append({"source": source, "page": page, "ocr": bool(meta.get("ocr"))})
        if len(sources) == MAX_SOURCES:
            break
    return sources


def format_sources(sources: list[dict]) -> str:
    if not sources:
        return ""
    lines = []
    for s in sources:
        name = (
            "текст, добавленный вручную" if s["source"] == "user_input" else s["source"]
        )
        line = f"  • {name}"
        if s["page"]:
            line += f", стр. {s['page']}"
        if s["ocr"]:
            line += " (скан)"
        lines.append(line)
    return "Источники:\n" + "\n".join(lines)


def ask_question(question: str) -> dict:
    """Возвращает {"answer": str, "sources": list[dict]}. Бот сам оформит источники."""
    query_embedding = embedder.embed_single(question)
    context_chunks = vectorstore.search(query_embedding, top_k=5)
    if not context_chunks:
        return {"answer": "По вашему запросу информация не найдена", "sources": []}

    if DEBUG:
        for c in context_chunks:
            meta = c["metadata"]
            print(
                f"[{c['distance']:.3f}] {meta['source']} стр.{meta.get('page')}: {c['text'][:80]!r}"
            )

    answer = generator.generate_answer(question, context_chunks)
    if NO_ANSWER_MARKER in answer.lower():
        return {"answer": answer, "sources": []}
    return {"answer": answer, "sources": collect_sources(context_chunks)}


if __name__ == "__main__":
    print("=== ЛОКАЛЬНЫЙ ВТОРОЙ МОЗГ ===")
    print(
        "Команды: 'add <текст>', 'ask <вопрос>', 'load <путь>', 'index', 'list', 'delete <имя файла>', 'exit'\n"
    )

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
            result = ask_question(question)
            print(f"\nБот: {result['answer']}")
            if result["sources"]:
                print(format_sources(result["sources"]))
            print()

        elif user_input.startswith("load "):
            index_file(user_input[5:].strip().strip('"'))

        elif user_input == "index":
            index_folder()

        elif user_input == "list":
            documents = list_documents()
            if not documents:
                print("База пуста\n")
            else:
                print(f"Документов в базе: {len(documents)}")
                for i, doc in enumerate(documents, 1):
                    print(f"  {i}. {doc['source']} ({doc['chunks']} чанков)")
                print()

        elif user_input.startswith("delete "):
            name = user_input[7:].strip().strip('"')
            removed = delete_document(name)
            if removed:
                print(f"Удалён {name}: {removed} чанков\n")
            else:
                print(
                    f"Документ не найден: {name}. Посмотрите точное имя командой list\n"
                )

        else:
            print(
                "Неизвестная команда. Используйте add, ask, load, index, list, delete или exit."
            )
