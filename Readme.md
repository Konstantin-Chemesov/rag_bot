# Краткая инструкция по использованию локального RAG-бота

1. Создать виртуальное окружение Python:  
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
Установить зависимости:
```bash
pip install -r requirements.txt
```

Создать базу знаний (см. task2):
- заполнить директорию raw_texts файлами с документами
- заполнить маппинг имен в документах для их замены
- выполнить скрипт replace_terms.py, чтобы скопировать документы в базу знаний с заменой имен

Можно сразу заполнять knowledge_base, не заполняя сырые тексты.

Сформировать FAISS-индекс:

```bash
python3 task3/build_index.py
```

Скачать в корневую директорию проекта LLM модель https://huggingface.co/dphn/dolphin-2.9-llama3-8b-gguf/resolve/main/dolphin-2.9-llama3-8b-q3_K_M.gguf

Запустить бота и вводить запросы в консоль:

```bash
python3 task4/rag_bot.py
```