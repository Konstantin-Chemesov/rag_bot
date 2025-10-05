from langchain.embeddings import HuggingFaceEmbeddings
import pickle
import numpy as np

# -------------------------
# 1. Создаём модель эмбеддингов
# -------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
embeddings_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

# -------------------------
# 2. Загружаем индекс и метаданные
# -------------------------
with open("task3/faiss_index.pkl", "rb") as f:
    data = pickle.load(f)

index = data["index"]
metadata = data["metadata"]
chunks = data["chunks"]

# -------------------------
# 3. Формируем запрос
# -------------------------
query = "Where can Reptillia return home?"
top_k = 3

query_vector = np.array(embeddings_model.embed_query(query), dtype="float32").reshape(1, -1)
distances, indices = index.search(query_vector, top_k)

# -------------------------
# 4. Вывод результатов
# -------------------------
for rank, idx in enumerate(indices[0]):
    print(f"Rank {rank+1}:")
    print(f"Source: {metadata[idx]['source']} | Chunk ID: {metadata[idx]['chunk_id']}")
    print(f"Text: {chunks[idx][:300]}...\n")
