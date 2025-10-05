import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
import faiss
import pickle
import numpy as np

# -------------------------
# Настройки
# -------------------------
KNOWLEDGE_FOLDER = "task2/knowledge_base"  # ваша база после подмены терминов
INDEX_FILE = "task3/faiss_index.pkl"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # выбранная модель эмбеддингов
CHUNK_SIZE = 300  # слов
CHUNK_OVERLAP = 50  # слов

# -------------------------
# 1. Загружаем модель эмбеддингов
# -------------------------
embeddings_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
embedding_dim = np.array(embeddings_model.embed_query("test"), dtype="float32").shape[0]


# -------------------------
# 2. Загружаем тексты
# -------------------------
documents = []
metadata = []

for filename in os.listdir(KNOWLEDGE_FOLDER):
    if filename.endswith(".txt") or filename.endswith(".md"):
        path = os.path.join(KNOWLEDGE_FOLDER, filename)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
            documents.append(text)
            metadata.append({"source": filename})

# -------------------------
# 3. Разбиваем на чанки
# -------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

all_chunks = []
all_metadata = []

for i, doc in enumerate(documents):
    chunks = splitter.split_text(doc)
    for j, chunk in enumerate(chunks):
        all_chunks.append(chunk)
        all_metadata.append({
            "source": metadata[i]["source"],
            "chunk_id": j
        })

print(f"Total chunks created: {len(all_chunks)}")

# -------------------------
# 4. Генерируем эмбеддинги
# -------------------------

vectors = [embeddings_model.embed_query(chunk) for chunk in all_chunks]
vectors = np.array(vectors).astype("float32")

# -------------------------
# 5. Создаем FAISS индекс
# -------------------------
index = faiss.IndexFlatL2(embedding_dim)
index.add(vectors)
print(f"FAISS index has {index.ntotal} vectors.")

# -------------------------
# 6. Сохраняем индекс + метаданные
# -------------------------
with open(INDEX_FILE, "wb") as f:
    pickle.dump({
        "index": index,
        "metadata": all_metadata,
        "chunks": all_chunks
    }, f)

print(f"Index saved to {INDEX_FILE}")
