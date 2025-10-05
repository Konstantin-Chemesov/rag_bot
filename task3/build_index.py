from langchain.embeddings import HuggingFaceEmbeddings

# Используем ту же модель, что и раньше
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Создаём FAISS индекс
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

kb_folder = "task2/knowledge_base"

texts = []
metadatas = []

for fn in os.listdir(kb_folder):
    if fn.endswith(".txt") or fn.endswith(".md"):
        with open(os.path.join(kb_folder, fn), "r", encoding="utf-8") as f:
            doc = f.read()
        splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        chunks = splitter.split_text(doc)
        texts.extend(chunks)
        metadatas.extend([{"source": fn}] * len(chunks))

vectorstore = FAISS.from_texts(texts, embeddings_model, metadatas=metadatas)
vectorstore.save_local("task3/faiss_index")
