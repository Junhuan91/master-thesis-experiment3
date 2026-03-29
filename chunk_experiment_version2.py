import os
import json
from pathlib import Path
from collections import defaultdict

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


from build_nodes import nodes

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
Settings.embed_model = embed_model

index = VectorStoreIndex(nodes)
retriever = index.as_retriever(similarity_top_k=20)
print("✅ Index loaded successfully!")

TRANSCRIPT_DIR = "participant_transcripts/"
#TEST_IDS = ["308", "309", "311", "319", "325"]  # 取5个患者做实验
TEST_IDS = ["300", "301", "302", "303", "304"]
CHUNK_CONFIGS = [
    {"chunk_size": 80, "chunk_overlap": 20},
    {"chunk_size": 100, "chunk_overlap": 20},
    {"chunk_size": 200, "chunk_overlap": 40},
    {"chunk_size": 300, "chunk_overlap": 60},
    {"chunk_size": 512, "chunk_overlap": 100},
]

# ─────────────────────────────────────────
def load_transcript(txt_path: str) -> str:
    with open(txt_path, "r", encoding="utf-8") as f:
        return f.read()

def chunk_transcript(transcript: str, chunk_size: int, chunk_overlap: int):
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(transcript)

def analyze_chunks(chunks, retriever, score_threshold=0.58):
    """对每个 chunk 做检索，收集症状命中统计"""
    symptom_hits = defaultdict(set)   # item_id → 命中的 chunk 索引集合
    score_list = []
    empty_chunks = 0

    for i, chunk in enumerate(chunks):
        results = retriever.retrieve(chunk)
        top_results = [r for r in results if r.score >= score_threshold]

        if not top_results:
            empty_chunks += 1
            continue

        for r in top_results:
            item_id = r.node.metadata["item_id"]
            symptom_hits[item_id].add(i)
            score_list.append(r.score)

    return {
        "total_chunks": len(chunks),
        "empty_chunks": empty_chunks,            # 没有命中任何症状的 chunk 数
        "hit_rate": 1 - empty_chunks / len(chunks),  # chunk 命中率
        "unique_symptoms_detected": len(symptom_hits),  # 检测到的不同症状数
        "avg_score": sum(score_list) / len(score_list) if score_list else 0,
        "symptom_coverage": {
            item_id: len(chunks_idx)
            for item_id, chunks_idx in symptom_hits.items()
        }
    }

# ─── 主实验循环 ───────────────────────────
print("=" * 70)
print(f"{'Participant':<15} {'ChunkSize':<12} {'NumChunks':<12} "
      f"{'HitRate':<12} {'Symptoms':<12} {'AvgScore':<10}")
print("=" * 70)

all_results = {}

for pid in TEST_IDS:
    txt_path = os.path.join(TRANSCRIPT_DIR, f"{pid}.txt")
    if not os.path.exists(txt_path):
        print(f"[WARNING] {txt_path} not found, skipping.")
        continue

    transcript = load_transcript(txt_path)
    all_results[pid] = {}

    for cfg in CHUNK_CONFIGS:
        cs = cfg["chunk_size"]
        co = cfg["chunk_overlap"]

        chunks = chunk_transcript(transcript, cs, co)
        stats = analyze_chunks(chunks, retriever)

        all_results[pid][cs] = stats

        print(f"{pid:<15} {cs:<12} {stats['total_chunks']:<12} "
              f"{stats['hit_rate']:.2%}{'':>4} "
              f"{stats['unique_symptoms_detected']:<12} "
              f"{stats['avg_score']:.4f}")

    print("-" * 70)

# ─── 汇总：每种 chunk size 的平均表现 ────
print("\n📊 汇总：各 Chunk Size 平均表现")
print("=" * 50)

for cfg in CHUNK_CONFIGS:
    cs = cfg["chunk_size"]
    hit_rates, sym_counts, avg_scores, chunk_counts = [], [], [], []

    for pid in all_results:
        if cs in all_results[pid]:
            s = all_results[pid][cs]
            hit_rates.append(s["hit_rate"])
            sym_counts.append(s["unique_symptoms_detected"])
            avg_scores.append(s["avg_score"])
            chunk_counts.append(s["total_chunks"])

    print(f"\nChunk Size = {cs}")
    print(f"  平均 chunk 数量    : {sum(chunk_counts)/len(chunk_counts):.1f}")
    print(f"  平均命中率         : {sum(hit_rates)/len(hit_rates):.2%}")
    print(f"  平均检测症状数     : {sum(sym_counts)/len(sym_counts):.1f} / 8")
    print(f"  平均相似度得分     : {sum(avg_scores)/len(avg_scores):.4f}")

# ─── 保存详细结果 ─────────────────────────
#with open("chunk_experiment_results_depression.json", "w", encoding="utf-8") as f:
    #json.dump(all_results, f, indent=2, ensure_ascii=False)

with open("chunk_experiment_results.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print("\n✅ 详细结果已保存到 chunk_experiment_results.json")
