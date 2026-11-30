from typing import List
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        print(f"Загрузка модели {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("Модель загружена!")

    def embed(self, texts: List[str], batch_size: int = 32) -> List[float]:
        if not texts:
            return []
        
        all_embeddings = []

        for i in range (0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.model.encode(batch)
            all_embeddings.extend(embeddings.tolist())
        return all_embeddings

    def embed_single(self, text: str) -> List[float]:
        return self.embed([text])[0]        

if __name__ == "__main__":
    embedder = Embedder()
    
    texts = [
        "Машина едет по дороге",
        "Автомобиль движется по трассе",
        "Яблоко красное и сладкое"
    ]
    
    embeddings = embedder.embed(texts)
    
    print(f"Количество векторов: {len(embeddings)}")
    print(f"Длина первого вектора: {len(embeddings[0])}")
    print(f"Первые 5 чисел: {embeddings[0][:5]}")
    
    single = embedder.embed_single("Тест")
    print(f"Длина одиночного вектора: {len(single)}")
