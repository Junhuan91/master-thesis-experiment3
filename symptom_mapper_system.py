# symptom_mapper_experiment.py
import os
from collections import defaultdict
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from build_nodes import nodes

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
SIMILARITY_THRESHOLD = 0.58   # 默认值，grid search会覆盖它
TOP_K = 20
TRANSCRIPT_DIR = "participant_transcripts_clean/"

PHQ8_ITEMS = {
    1: "Anhedonia", 2: "Depressed Mood", 3: "Sleep Problems",
    4: "Fatigue", 5: "Appetite Problems", 6: "Low Self-Worth",
    7: "Concentration Problems", 8: "Psychomotor Problems"
}

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
Settings.embed_model = embed_model
index = VectorStoreIndex(nodes)
retriever = index.as_retriever(similarity_top_k=TOP_K)
print("Index loaded successfully!\n")

def load_transcript(txt_path):
    with open(txt_path, "r", encoding="utf-8") as f:
        return f.read()

def chunk_transcript(transcript):
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_text(transcript)

def compute_confidence(hit_count, unique_chunks, max_score, node_types):
    score = 0
    if max_score >= 0.64: score += 3
    elif max_score >= 0.61: score += 2
    else: score += 1
    if unique_chunks >= 3: score += 3
    elif unique_chunks == 2: score += 2
    else: score += 1
    meaningful_types = node_types - {"severity_indicator", "full_item", "denial_pattern"}
    if len(meaningful_types) >= 2: score += 2
    elif len(meaningful_types) == 1: score += 1
    if hit_count >= 5: score += 2
    elif hit_count >= 3: score += 1
    if score >= 8: return "HIGH"
    elif score >= 5: return "MEDIUM"
    else: return "LOW"

# ✅ 新增 similarity_threshold 参数
def map_symptoms(participant_id: str, similarity_threshold: float = SIMILARITY_THRESHOLD) -> dict:
    txt_path = os.path.join(TRANSCRIPT_DIR, f"{participant_id}.txt")
    if not os.path.exists(txt_path):
        print(f"[ERROR] File not found: {txt_path}")
        return {}

    transcript = load_transcript(txt_path)
    chunks = chunk_transcript(transcript)
    print(f"[{participant_id}] Processing {len(chunks)} chunks...")

    symptom_data = defaultdict(lambda: {
        "symptom_name": "", "hit_count": 0, "unique_chunks": set(),
        "max_score": 0.0, "node_types_hit": set(),
        "matched_nodes": [], "patient_evidence": []
    })

    for chunk_idx, chunk in enumerate(chunks):
        results = retriever.retrieve(chunk)
        for r in results:
            if r.score < similarity_threshold:  # ✅ 用传入的参数
                continue
            meta = r.node.metadata
            item_id = meta["item_id"]
            node_type = meta["node_type"]
            if node_type in ("severity_indicator", "full_item", "denial_pattern"):
                continue
            d = symptom_data[item_id]
            d["symptom_name"] = meta["symptom_name"]
            d["hit_count"] += 1
            d["unique_chunks"].add(chunk_idx)
            d["node_types_hit"].add(node_type)
            if r.score > d["max_score"]:
                d["max_score"] = r.score
            matched_text = meta.get("source_text", "")
            if matched_text and matched_text not in d["matched_nodes"]:
                d["matched_nodes"].append(matched_text)
            chunk_preview = chunk.strip()
            if chunk_preview not in d["patient_evidence"]:
                d["patient_evidence"].append(chunk_preview)

    detected_symptoms = {}
    for item_id, d in symptom_data.items():
        unique_chunks_count = len(d["unique_chunks"])
        confidence = compute_confidence(
            hit_count=d["hit_count"], unique_chunks=unique_chunks_count,
            max_score=d["max_score"], node_types=d["node_types_hit"]
        )
        if confidence == "LOW":
            continue
        detected_symptoms[item_id] = {
            "symptom_name": d["symptom_name"], "hit_count": d["hit_count"],
            "unique_chunks": unique_chunks_count, "max_score": round(d["max_score"], 4),
            "node_types_hit": list(d["node_types_hit"]), "confidence": confidence,
            "matched_nodes": d["matched_nodes"][:8],
            "patient_evidence": d["patient_evidence"][:5]
        }

    undetected = [i for i in PHQ8_ITEMS if i not in detected_symptoms]
    return {
        "participant_id": participant_id,
        "total_chunks": len(chunks),
        "detected_symptoms": detected_symptoms,
        "detected_count": len(detected_symptoms),
        "undetected_items": undetected
    }
