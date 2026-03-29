# preprocess_transcripts.py
import os
import re

INPUT_DIR  = "participant_transcripts/"
OUTPUT_DIR = "participant_transcripts_clean/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def clean_transcript(text: str) -> str:
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\[[^\]]+\]', '', text)
    text = re.sub(r'\b(\w+(?:\s+\w+){0,3})\s+(?:\1\s+){2,}', r'\1 ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

for fname in os.listdir(INPUT_DIR):
    if not fname.endswith(".txt"):
        continue
    with open(os.path.join(INPUT_DIR, fname), "r") as f:
        raw = f.read()
    cleaned = clean_transcript(raw)
    with open(os.path.join(OUTPUT_DIR, fname), "w") as f:
        f.write(cleaned)

print(f"✅ 清洗完成，共处理 {len(os.listdir(OUTPUT_DIR))} 个文件")
