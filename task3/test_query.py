from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

# Модель эмбеддингов должна быть той же самой
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Загружаем индекс (локально)
vectorstore = FAISS.load_local(
    "task3/faiss_index",
    embeddings=embeddings_model,
    allow_dangerous_deserialization=True  # безопасно, если индекс ваш
)

# Проверяем, есть ли документы
print(f"Total documents in index: {vectorstore.index.ntotal}")

# Поиск
query = "Where can Reptillia return home?"
results = vectorstore.similarity_search(query, k=3)

for i, doc in enumerate(results):
    print(f"Rank {i+1}: {doc.metadata['source']}")
    print(doc.page_content[:300], "...\n")
