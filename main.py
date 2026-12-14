import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.chunker import split_text
from core.embedder import Embedder
from core.vectorstore import VectorStore
from core.generator import Generator

print("Инициализация системы...")
embedder = Embedder()  # загрузит модель эмбеддингов
vectorstore = VectorStore()  # подключится к ChromaDB
generator = Generator()  # загрузит Qwen
print("Система готова к работе!\n")

def index_text(text: str, source_name: str = "user_input"):
    chunks = split_text(text)
    embedder = embedder.embed(chunks)
    metadata = [{"source": source_name, "type": "text"} for _ in chunks]
    vectorstore.add_documents(chunks, embeddings, metadata)

def ask_question(question: str) -> str:
    query_embedding = embedder.embed_single(question)
    context_chunks = vectorstore.search(query_embedding, top_k=3)
    if not context_chunks:
        print("По вашему запросу информация не найдена")
    answer = generator.generate_answer(question, context_chunks)
    return answer

if __name__ == "__main__":
    print("=== ЛОКАЛЬНЫЙ ВТОРОЙ МОЗГ ===")
    print("Команды: 'add <текст>' - добавить текст, 'ask <вопрос>' - спросить, 'exit' - выйти\n")
    
    while True:
        user_input = input("Вы: ").strip()
        
        if user_input.lower() == 'exit':
            break
            
        if user_input.startswith('add '):
            text_to_add = user_input[4:]
            index_text(text_to_add)
            
        elif user_input.startswith('ask '):
            question = user_input[4:]
            print("\nДумаю...")
            answer = ask_question(question)
            print(f"\nБот: {answer}\n")
            
        else:
            print("Неизвестная команда. Используйте 'add' или 'ask'.")