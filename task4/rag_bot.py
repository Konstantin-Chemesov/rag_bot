from langchain.chains import RetrievalQA
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import LlamaCpp

# -------------------------------
# 1. Эмбеддинги и индекс
# -------------------------------
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(
    "task3/faiss_index",
    embeddings=embeddings_model,
    allow_dangerous_deserialization=True
)

# -------------------------------
# 2. Локальная LLaMA 8B
# -------------------------------
llm = LlamaCpp(
    model_path="dolphin-2.9-llama3-8b-q3_K_M.gguf",  # путь к вашей LLaMA-8B
    n_ctx=2048,
    n_threads=8,       # количество CPU потоков
    n_batch=8          # размер батча для генерации
)

# -------------------------------
# 3. RetrievalQA
# -------------------------------
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    chain_type="stuff"
)

# -------------------------------
# 4. Few-shot + CoT (просто как текст, можно интегрировать через PromptTemplate)
# -------------------------------
few_shot = """
Q: What is the capital of planet Ti’lora?
A: The capital of planet Ti’lora is Syron.

Q: Who protects the Rept-Scale Chariot in ZZ-Reptiland?
A: Guardian Reptoids protect the Rept-Scale Chariot in ZZ-Reptiland.
"""

system_prompt = """
You are an assistant that explains reasoning before answering.
1. Identify what you are searching for.
2. Reference the document snippet.
3. Give the final answer.
4. Always write yous steps about finding answers
"""

# -------------------------------
# 5. REPL
# -------------------------------
print("Local RAG-bot with LLaMA 8B ready. Type 'exit' to quit.")
while True:
    query = input("\nQ: ")
    if query.lower() in ["exit", "quit"]:
        break
    try:
        # Передаем просто текст запроса — RetrievalQA добавляет найденные документы
        answer = qa.run(query)
    except Exception as e:
        print(f"Error: {e}")
        answer = "I don't know."
    print(f"A: {answer}")
