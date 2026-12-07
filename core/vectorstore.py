import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any

class VectorStore():
    def __init__(self, collection_name: str = "my_brain", persist_directory: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_documents(self, chunks: List[str], embeddings: List[List[float]], metadata: List[Dict[str, Any]]):
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        self.collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadata,
            ids=ids
        )

    def search(self, query_embedding: List[float], top_k: int = 3) -> List[Dict[str, Any]]: 
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        formatted_results = []
        for i in range(len(results['documents'][0])):
                formatted_results.append({
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                })
        return formatted_results


    def count(self) -> int:
        return self.collection.count()

if __name__ == "__main__":
    # Создай объект
    store = VectorStore()
    
    # Тестовые данные
    chunks = [
        "Python - это язык программирования",
        "Машины работают на бензине",
        "Искусственный интеллект развивается быстро"
    ]
    
    # Эмбеддинги (заглушки для теста)
    embeddings = [
        [0.1] * 384,
        [0.2] * 384,
        [0.3] * 384
    ]
    
    # Метаданные
    metadata = [
        {"source": "test.txt", "type": "text"},
        {"source": "test.txt", "type": "text"},
        {"source": "test.txt", "type": "text"}
    ]
    
    # Добавь документы
    store.add_documents(chunks, embeddings, metadata)
    print(f"Добавлено документов: {store.count()}")
    
    # Тест поиска
    query_embedding = [0.15] * 384
    results = store.search(query_embedding, top_k=2)
    
    print(f"\nНайдено результатов: {len(results)}")
    for i, result in enumerate(results):
        print(f"Результат {i+1}:")
        print(f"  Текст: {result['text'][:50]}...")
        print(f"  Расстояние: {result['distance']:.3f}")
        print(f"  Метаданные: {result['metadata']}")

