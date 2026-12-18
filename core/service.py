import hashlib
from pathlib import Path
from typing import Any

from core.chunker import split_text
from core.embedder import Embedder
from core.generator import Generator
from core.parsers import parse_file, supported_extensions
from core.vectorstore import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_db"
MAX_SOURCES = 3
# Чанки дальше этого косинусного расстояния считаются не относящимися к вопросу.
# Значение подбирается на своих документах: python -m tools.check_relevance
DEFAULT_MAX_DISTANCE = 0.25
NOT_FOUND_ANSWER = "В твоих документах про это ничего не нашлось."
NO_ANSWER_MARKER = "нет ответа"
PAGE_TYPES = {"pdf"}


def get_file_hash(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def format_sources(sources: list[dict[str, Any]]) -> str:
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

    def index_text(
        self,
        text: str,
        source_name: str = "user_input",
        user_id: str | None = None,
    ) -> int:
        chunks = split_text(text)
        if not chunks:
            return 0
        embeddings = self.embedder.embed(chunks)
        metadata = []
        for _ in chunks:
            meta: dict[str, Any] = {"source": source_name, "type": "text"}
            if user_id is not None:
                meta["user_id"] = user_id
            metadata.append(meta)
        self.vectorstore.add_documents(chunks, embeddings, metadata)
        return len(chunks)

    def index_file(
        self,
        path: str | Path,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        path = Path(path)
        try:
            file_hash = get_file_hash(path)
            if self.vectorstore.has_file(file_hash, user_id=user_id):
                return {
                    "status": "duplicate",
                    "file": path.name,
                    "chunks": 0,
                    "message": f"Файл уже в базе: {path.name}",
                }

            pages = parse_file(path)
            chunks: list[str] = []
            metadata: list[dict[str, Any]] = []
            file_type = path.suffix.lower().lstrip(".")

            for page in pages:
                for chunk in split_text(page["text"]):
                    chunks.append(chunk)
                    meta: dict[str, Any] = {
                        **page["metadata"],
                        "file_hash": file_hash,
                        "type": file_type,
                    }
                    if user_id is not None:
                        meta["user_id"] = user_id
                    metadata.append(meta)

            if not chunks:
                return {
                    "status": "empty",
                    "file": path.name,
                    "chunks": 0,
                    "message": f"В файле нет текста: {path.name}",
                }

            embeddings = self.embedder.embed(chunks)
            self.vectorstore.add_documents(chunks, embeddings, metadata)
            return {
                "status": "added",
                "file": path.name,
                "chunks": len(chunks),
                "message": f"Добавлен {path.name}: {len(chunks)} чанков",
            }
        except Exception as e:
            return {
                "status": "error",
                "file": path.name,
                "chunks": 0,
                "message": f"Ошибка при обработке {path.name}: {e}",
            }

    def list_documents(self, user_id: str | None = None) -> list[dict[str, Any]]:
        return self.vectorstore.list_files(user_id=user_id)

    def delete_document(self, name: str, user_id: str | None = None) -> int:
        return self.vectorstore.delete_file(name, user_id=user_id)

    def collect_sources(self, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
            if len(sources) == self.max_sources:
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
        query_embedding = self.embedder.embed_single(question)
        context_chunks = self.vectorstore.search(
            query_embedding,
            top_k=top_k,
            user_id=user_id,
        )
        if self.debug:
            for c in context_chunks:
                meta = c["metadata"]
                print(
                    f"[{c['distance']:.3f}] {meta['source']} стр.{meta.get('page')}: {c['text'][:80]!r}"
                )

        context_chunks = self.filter_relevant(context_chunks)
        if not context_chunks:
            return {"answer": NOT_FOUND_ANSWER, "sources": [], "found": False}

        answer = self.generator.generate_answer(question, context_chunks)
        if self.no_answer_marker in answer.lower():
            return {"answer": answer, "sources": [], "found": False}
        return {
            "answer": answer,
            "sources": self.collect_sources(context_chunks),
            "found": True,
        }