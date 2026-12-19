import logging
import uuid
from typing import Any

import chromadb

logger = logging.getLogger(__name__)

# Косинусное расстояние: 0 = тексты совпадают по смыслу, ~1 = не связаны.
# Именно в этой метрике работает порог релевантности в BrainService.
DISTANCE_SPACE = "cosine"


class VectorStore:
    def __init__(
        self, collection_name: str = "my_brain", persist_directory: str = "./chroma_db"
    ):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": DISTANCE_SPACE}
        )
        self.is_cosine = self._check_space()

    def _check_space(self) -> bool:
        """У уже существующей коллекции метрику сменить нельзя: если она старая (L2),
        порог релевантности считался бы неверно. Предупреждаем и просим мигрировать."""
        space = (self.collection.metadata or {}).get("hnsw:space")
        if space != DISTANCE_SPACE:
            logger.warning(
                "Коллекция использует метрику %r, а не %r. Порог релевантности "
                "отключён. Запусти: python -m tools.migrate_to_cosine",
                space or "l2 (по умолчанию)",
                DISTANCE_SPACE,
            )
            return False
        return True

    @staticmethod
    def _build_where(**conditions) -> dict | None:
        """Собирает фильтр Chroma из условий. Условия со значением None пропускаются.

        Нужно для будущего бота: user_id=None сейчас (консоль, один пользователь),
        а в боте сюда будет приходить id пользователя Telegram.
        """
        conditions = {k: v for k, v in conditions.items() if v is not None}
        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions
        return {"$and": [{k: v} for k, v in conditions.items()]}

    def add_documents(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: list[dict[str, Any]],
    ):
        ids = [str(uuid.uuid4()) for _ in chunks]
        self.collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadata,
            ids=ids,
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=self._build_where(user_id=user_id),
        )

        formatted_results = []
        for i in range(len(results["documents"][0])):
            formatted_results.append(
                {
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "distance": results["distances"][0][i],
                }
            )
        return formatted_results

    def page_chunks(self, meta, user_id):
        where = self._build_where(
            file_hash=meta["file_hash"], source=meta["source"],
            page=meta.get("page"), user_id=user_id,
        )
        rows = self.collection.get(where=where, include=["documents", "metadatas"])
        return [
            {"text": text, "metadata": data}
            for text, data in zip(rows["documents"], rows["metadatas"])
            if data.get("user_id") == user_id and data.get("page") == meta.get("page")
        ]

    def count(self) -> int:
        return self.collection.count()

    def has_file(self, file_hash: str, user_id: str | None = None) -> bool:
        where = self._build_where(file_hash=file_hash, user_id=user_id)
        result = self.collection.get(where=where, limit=1)
        return len(result["ids"]) > 0

    def list_files(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Список документов: имя источника, тип, число чанков, страниц (PDF) и дата добавления.

        Сначала идут новые; у данных, добавленных до появления даты, она None.
        """
        data = self.collection.get(
            where=self._build_where(user_id=user_id),
            include=["metadatas"],
        )
        files: dict[str, dict[str, Any]] = {}
        for meta in data["metadatas"]:
            source = meta.get("source", "неизвестно")
            entry = files.setdefault(
                source,
                {
                    "source": source,
                    "type": meta.get("type", ""),
                    "chunks": 0,
                    "pages": set(),
                    "added_at": None,
                },
            )
            entry["chunks"] += 1
            if meta.get("type") == "pdf" and meta.get("page") is not None:
                entry["pages"].add(meta["page"])
            added = meta.get("added_at")
            if added and (entry["added_at"] is None or added < entry["added_at"]):
                entry["added_at"] = added

        result = list(files.values())
        for entry in result:
            entry["pages"] = len(entry["pages"]) or None
        result.sort(key=lambda f: f["source"].lower())
        result.sort(key=lambda f: f["added_at"] or "", reverse=True)
        return result

    def delete_file(self, source: str, user_id: str | None = None) -> int:
        """Удаляет все чанки документа по имени источника. Возвращает число удалённых чанков."""
        where = self._build_where(source=source, user_id=user_id)
        ids = self.collection.get(where=where, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)
