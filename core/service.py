import hashlib
import logging
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from core.chunker import split_text
from core.citations import direct_notes, resolve_quotes
from core.embedder import Embedder
from core.evidence import select_evidence
from core.generator import Generator
from core.parsers import parse_file, supported_extensions
from core.people import asks_for_people, expand_people_query, extract_people
from core.vectorstore import VectorStore

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_db"
MAX_SOURCES = 3
# Чанки дальше этого косинусного расстояния считаются не относящимися к вопросу.
# Значение подбирается на своих документах: python -m tools.check_relevance
DEFAULT_MAX_DISTANCE = 0.25
NOT_FOUND_ANSWER = "В твоих документах про это ничего не нашлось."
NO_ANSWER_MARKER = "нет ответа"
PAGE_TYPES = {"pdf"}
NOTE_TITLE_LEN = 40

# progress(stage, current, total): "read" | "ocr" (стр. current из total) | "embed" (total чанков)
ProgressCallback = Callable[[str, "int | None", "int | None"], None]


def get_file_hash(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def display_source(source: str) -> str:
    """Имя источника для показа человеку (старые заметки хранились как user_input)."""
    return "Заметка без названия" if source == "user_input" else source


def make_unique_name(name: str, existing: set[str]) -> str:
    """Если такое имя уже есть, добавляет « (2)», « (3)»… перед расширением."""
    if name not in existing:
        return name
    stem, ext = os.path.splitext(name)
    if ext.lower() not in supported_extensions():
        stem, ext = name, ""
    n = 2
    while f"{stem} ({n}){ext}" in existing:
        n += 1
    return f"{stem} ({n}){ext}"


def note_title(text: str) -> str:
    """Имя заметки: первая непустая строка, обрезанная до NOTE_TITLE_LEN символов."""
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    first = " ".join(first.split())
    if len(first) > NOTE_TITLE_LEN:
        first = first[: NOTE_TITLE_LEN - 1].rstrip() + "…"
    return f"Заметка: {first}" if first else "Заметка"


def _now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M")


def _report(progress: ProgressCallback | None, stage: str, current=None, total=None):
    if progress is None:
        return
    try:
        progress(stage, current, total)
    except Exception:  # прогресс не должен ломать индексацию
        logger.debug("progress callback failed", exc_info=True)


def format_sources(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return ""
    lines = []
    for s in sources:
        line = f"  • {display_source(s['source'])}"
        if s["page"]:
            line += f", стр. {s['page']}"
        if s["ocr"]:
            line += " (скан)"
        lines.append(line)
    return "Источники:\n" + "\n".join(lines)


class BrainService:
    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_CHROMA_DIR,
        collection_name: str = "my_brain",
        embedder: Embedder | None = None,
        vectorstore: VectorStore | None = None,
        generator: Generator | None = None,
        max_sources: int = MAX_SOURCES,
        max_distance: float | None = DEFAULT_MAX_DISTANCE,
        no_answer_marker: str = NO_ANSWER_MARKER,
        debug: bool = False,
    ) -> None:
        self.persist_directory = str(persist_directory)
        self.collection_name = collection_name
        self._embedder = embedder
        self._vectorstore = vectorstore
        self._generator = generator
        self.max_sources = max_sources
        # None = не отсекать чанки по релевантности
        self.max_distance = max_distance
        self.no_answer_marker = no_answer_marker
        self.debug = debug

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    @property
    def vectorstore(self) -> VectorStore:
        if self._vectorstore is None:
            self._vectorstore = VectorStore(
                collection_name=self.collection_name,
                persist_directory=self.persist_directory,
            )
        return self._vectorstore

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._generator = Generator()
        return self._generator

    def initialize(self) -> None:
        _ = self.embedder
        _ = self.vectorstore
        _ = self.generator

    @staticmethod
    def supported_extensions() -> set[str]:
        return supported_extensions()

    def _unique_source(self, name: str, user_id: str | None) -> str:
        existing = {d["source"] for d in self.list_documents(user_id)}
        return make_unique_name(name, existing)

    def index_text(
        self,
        text: str,
        source_name: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Сохраняет заметку. Без source_name имя берётся из первой строки текста."""
        chunks = split_text(text)
        if not chunks:
            return {"status": "empty", "file": "", "chunks": 0, "message": "Пустой текст"}
        source = self._unique_source(source_name or note_title(text), user_id)
        embeddings = self.embedder.embed(chunks)
        stamp = _now_stamp()
        metadata = []
        for _ in chunks:
            meta: dict[str, Any] = {"source": source, "type": "text", "added_at": stamp}
            if user_id is not None:
                meta["user_id"] = user_id
            metadata.append(meta)
        self.vectorstore.add_documents(chunks, embeddings, metadata)
        return {
            "status": "added",
            "file": source,
            "chunks": len(chunks),
            "message": f"Заметка сохранена: {source}",
        }

    def index_file(
        self,
        path: str | Path,
        user_id: str | None = None,
        display_name: str | None = None,
        progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Индексирует файл. display_name: имя в базе (по умолчанию имя файла)."""
        path = Path(path)
        name = display_name or path.name
        try:
            file_hash = get_file_hash(path)
            if self.vectorstore.has_file(file_hash, user_id=user_id):
                return {
                    "status": "duplicate",
                    "file": name,
                    "chunks": 0,
                    "message": f"Такой файл уже есть в базе: {name}",
                }

            _report(progress, "read")
            pages = parse_file(path, progress=progress)
            source = self._unique_source(name, user_id)
            file_type = path.suffix.lower().lstrip(".")
            stamp = _now_stamp()

            chunks: list[str] = []
            metadata: list[dict[str, Any]] = []
            for page in pages:
                for chunk in split_text(page["text"]):
                    chunks.append(chunk)
                    meta: dict[str, Any] = {
                        **page["metadata"],
                        "source": source,
                        "file_hash": file_hash,
                        "type": file_type,
                        "added_at": stamp,
                    }
                    if user_id is not None:
                        meta["user_id"] = user_id
                    metadata.append(meta)

            if not chunks:
                return {
                    "status": "empty",
                    "file": name,
                    "chunks": 0,
                    "message": f"В файле нет текста: {name}",
                }

            _report(progress, "embed", None, len(chunks))
            embeddings = self.embedder.embed(chunks)
            self.vectorstore.add_documents(chunks, embeddings, metadata)
            return {
                "status": "added",
                "file": source,
                "chunks": len(chunks),
                "message": f"Добавлен {source}: {len(chunks)} чанков",
            }
        except Exception as e:
            logger.exception("Не удалось проиндексировать %s", name)
            return {
                "status": "error",
                "file": name,
                "chunks": 0,
                "message": f"Не удалось обработать файл {name}",
                "detail": str(e),
            }

    def list_documents(self, user_id: str | None = None) -> list[dict[str, Any]]:
        return self.vectorstore.list_files(user_id=user_id)

    def delete_document(self, name: str, user_id: str | None = None) -> int:
        return self.vectorstore.delete_file(name, user_id=user_id)

    def collect_sources(self, chunks: list[dict[str, Any]], *, limit: bool = True) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        seen: set[tuple[str, Any]] = set()
        for chunk in chunks:
            meta = chunk["metadata"]
            source = meta.get("source", "неизвестно")
            page = meta.get("page") if meta.get("type") in PAGE_TYPES else None
            key = (source, page)
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {"source": source, "page": page, "ocr": bool(meta.get("ocr"))}
            )
            if limit and len(sources) == self.max_sources:
                break
        return sources

    def filter_relevant(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Оставляет только чанки, достаточно близкие к вопросу.

        Если метрика коллекции старая (не cosine) или порог выключен, фильтр
        не применяется: сравнивать расстояния с порогом в другой метрике нельзя.
        """
        if self.max_distance is None or not self.vectorstore.is_cosine:
            return chunks
        return [c for c in chunks if c["distance"] <= self.max_distance]

    def ask_question(
        self,
        question: str,
        user_id: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Возвращает answer, sources, found, а также chunks (на чём основан ответ)
        и best_distance (расстояние до лучшего найденного чанка)."""
        question = expand_people_query(question)
        query_embedding = self.embedder.embed_single(question)
        found_chunks = self.vectorstore.search(
            query_embedding,
            top_k=top_k,
            user_id=user_id,
        )
        best_distance = found_chunks[0]["distance"] if found_chunks else None
        if self.debug:
            for c in found_chunks:
                meta = c["metadata"]
                print(
                    f"[{c['distance']:.3f}] {meta['source']} стр.{meta.get('page')}: {c['text'][:80]!r}"
                )

        context_chunks = self.filter_relevant(found_chunks)
        result: dict[str, Any] = {
            "answer": NOT_FOUND_ANSWER,
            "sources": [],
            "cited_chunks": [],
            "found": False,
            "chunks": [],
            "best_distance": best_distance,
        }
        if not context_chunks:
            return result

        direct = None
        if asks_for_people(question):
            direct = extract_people(
                question, context_chunks, lambda meta: self.vectorstore.page_chunks(meta, user_id)
            )
        else:
            direct = direct_notes(question, context_chunks)
        if not direct:
            evidence = select_evidence(question, context_chunks, query_embedding, self.embedder)
            if evidence:
                direct = evidence.quote, [evidence.chunk]
        if direct:
            answer, cited = direct
            texts = [(c["metadata"], c["text"]) for c in context_chunks]
            context_chunks = context_chunks + [
                c for c in cited if (c["metadata"], c["text"]) not in texts
            ]
        else:
            answer = self.generator.generate_answer(question, context_chunks)
            answer, cited = resolve_quotes(answer, context_chunks, question)
        result["chunks"] = context_chunks
        if not answer:
            return result
        result["answer"] = answer
        if self.no_answer_marker in answer.lower():
            return result
        result["found"] = True
        result["cited_chunks"] = cited
        result["sources"] = self.collect_sources(cited, limit=False)
        return result
