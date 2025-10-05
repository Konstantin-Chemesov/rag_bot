import json
import os
import re

# Загружаем словарь замен
with open("task2/terms_map.json", "r", encoding="utf-8") as f:
    terms = json.load(f)

src_folder = "task2/raw_texts"
dst_folder = "task2/knowledge_base"

os.makedirs(dst_folder, exist_ok=True)

def replace_term(match, replacement):
    word = match.group(0)
    # Сохраняем верхний регистр первого символа, если нужно
    if word[0].isupper():
        return replacement[0].upper() + replacement[1:]
    else:
        return replacement.lower()

for filename in os.listdir(src_folder):
    if filename.endswith(".txt") or filename.endswith(".md"):
        with open(os.path.join(src_folder, filename), "r", encoding="utf-8") as f:
            text = f.read()

        # замена всех терминов с учетом регистра
        for original, new in terms.items():
            # создаем регэксп для поиска слова целиком, игнорируем регистр
            pattern = r'\b' + re.escape(original) + r'\b'
            text = re.sub(pattern, lambda m: replace_term(m, new), text, flags=re.IGNORECASE)

        # сохраняем результат
        with open(os.path.join(dst_folder, filename), "w", encoding="utf-8") as f:
            f.write(text)

print(f"Replacement complete. Files saved in '{dst_folder}'")
