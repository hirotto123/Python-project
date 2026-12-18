import uuid
from typing import Any

import chromadb


class VectorStore:
    def __init__(
        self, collection_name: str = "my_brain", persist_directory: str = "./chroma_db"
    ):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)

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

    def count(self) -> int:
        return self.collection.count()

    def has_file(self, file_hash: str, user_id: str | None = None) -> bool:
        where = self._build_where(file_hash=file_hash, user_id=user_id)
        result = self.collection.get(where=where, limit=1)
        return len(result["ids"]) > 0

    def list_files(self, user_id: str | None = None) -> list[dict[str, Any]]:
        """Список документов в базе: имя источника, тип и число чанков."""
        data = self.collection.get(
            where=self._build_where(user_id=user_id),
            include=["metadatas"],
        )
        files: dict[str, dict[str, Any]] = {}
        for meta in data["metadatas"]:
            source = meta.get("source", "неизвестно")
            entry = files.setdefault(
                source,
                {"source": source, "type": meta.get("type", ""), "chunks": 0},
            )
            entry["chunks"] += 1
        return sorted(files.values(), key=lambda f: f["source"].lower())

    def delete_file(self, source: str, user_id: str | None = None) -> int:
        """Удаляет все чанки документа по имени источника. Возвращает число удалённых чанков."""
        where = self._build_where(source=source, user_id=user_id)
        ids = self.collection.get(where=where, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)
