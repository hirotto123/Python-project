import uuid
from typing import Any

import chromadb


class VectorStore:
    def __init__(
        self, collection_name: str = "my_brain", persist_directory: str = "./chroma_db"
    ):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)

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
        self, query_embedding: list[float], top_k: int = 3
    ) -> list[dict[str, Any]]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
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

    def has_file(self, file_hash: str) -> bool:
        result = self.collection.get(where={"file_hash": file_hash}, limit=1)
        return len(result["ids"]) > 0
