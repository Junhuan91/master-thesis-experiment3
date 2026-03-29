# symptom_mapper_experiment.py

import os
from collections import defaultdict
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from build_nodes import nodes

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
SIMILARITY_THRESHOLD = 0.58

TOP_K = 20
TRANSCRIPT_DIR = "participant_transcripts_clean/"

PHQ8_ITEMS = {
    1: "Anhedonia",
    2: "Depressed Mood",
    3: "Sleep Problems",
    4: "Fatigue",
    5: "Appetite Problems",
    6: "Low Self-Worth",
    7: "Concentration Problems",
    8: "Psychomotor Problems"
}


embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
Settings.embed_model = embed_model
index = VectorStoreIndex(nodes)
retriever = index.as_retriever(similarity_top_k=TOP_K)
print("Index loaded successfully!\n")

def load_transcript(txt_path: str) -> str:
    with open(txt_path, "r", encoding="utf-8") as f:
        return f.read()


def chunk_transcript(transcript: str) -> list:
    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_text(transcript)


def compute_confidence(hit_count: int, unique_chunks: int,
                       max_score: float, node_types: set) -> str:
    """
    Compute overall confidence level for a detected symptom.
    Considers: similarity score, chunk frequency, node type diversity, hit count.
    """
    score = 0

    # 1. Max similarity score contribution
    if max_score >= 0.64:
        score += 3
    elif max_score >= 0.61:
        score += 2
    else:
        score += 1

    # 2. How many different chunks triggered this symptom
    if unique_chunks >= 3:
        score += 3
    elif unique_chunks == 2:
        score += 2
    else:
        score += 1

    # 3. Node type diversity
    # spoken_pattern + functional_impact both hit = stronger evidence
    meaningful_types = node_types - {"severity_indicator", "full_item","denial_pattern"}
    if len(meaningful_types) >= 2:
        score += 2
    elif len(meaningful_types) == 1:
        score += 1

    # 4. Total hit count
    if hit_count >= 5:
        score += 2
    elif hit_count >= 3:
        score += 1

    # Final confidence level
    if score >= 8:
        return "HIGH"
    elif score >= 5:
        return "MEDIUM"
    else:
        return "LOW"



def map_symptoms(participant_id: str) -> dict:
    """
    Read one participant's transcript and map to PHQ-8 symptoms.
    Returns a structured symptom dictionary.
    """
    txt_path = os.path.join(TRANSCRIPT_DIR, f"{participant_id}.txt")
    if not os.path.exists(txt_path):
        print(f"[ERROR] File not found: {txt_path}")
        return {}

    transcript = load_transcript(txt_path)
    chunks = chunk_transcript(transcript)
    print(f"[{participant_id}] Processing {len(chunks)} chunks...")

    # item_id  collected data
    symptom_data = defaultdict(lambda: {
        "symptom_name": "",
        "hit_count": 0,
        "unique_chunks": set(),
        "max_score": 0.0,
        "node_types_hit": set(),
        "matched_nodes": [],
        "patient_evidence": []
    })

    for chunk_idx, chunk in enumerate(chunks):
        results = retriever.retrieve(chunk)

        for r in results:
            if r.score < SIMILARITY_THRESHOLD:
                continue

            meta = r.node.metadata
            item_id = meta["item_id"]
            node_type = meta["node_type"]

            # Skip severity_indicator full_item and denial_pattern as direct evidence
            # they are too general and cause false positives
            if node_type in ("severity_indicator", "full_item","denial_pattern"):
                continue

            d = symptom_data[item_id]
            d["symptom_name"] = meta["symptom_name"]
            d["hit_count"] += 1
            d["unique_chunks"].add(chunk_idx)
            d["node_types_hit"].add(node_type)

            if r.score > d["max_score"]:
                d["max_score"] = r.score

            # Store matched node text (deduplicated)
            matched_text = meta.get("source_text", "")
            if matched_text and matched_text not in d["matched_nodes"]:
                d["matched_nodes"].append(matched_text)

            # Store patient original text (deduplicated)
            chunk_preview = chunk.strip()
            if chunk_preview not in d["patient_evidence"]:
                d["patient_evidence"].append(chunk_preview)

    detected_symptoms = {}
    for item_id, d in symptom_data.items():
        unique_chunks_count = len(d["unique_chunks"])
        confidence = compute_confidence(
            hit_count=d["hit_count"],
            unique_chunks=unique_chunks_count,
            max_score=d["max_score"],
            node_types=d["node_types_hit"]
        )
        if confidence == "LOW":
            continue

        detected_symptoms[item_id] = {
            "symptom_name": d["symptom_name"],
            "hit_count": d["hit_count"],
            "unique_chunks": unique_chunks_count,
            "max_score": round(d["max_score"], 4),
            "node_types_hit": list(d["node_types_hit"]),
            "confidence": confidence,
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


def print_symptom_report(result: dict):
    """Print a human-readable symptom report."""
    pid = result["participant_id"]
    print(f"\n{'='*60}")
    print(f"  Participant ID  : {pid}")
    print(f"  Detected        : {result['detected_count']} / 8 symptoms")
    print(f"  Not Detected    : {[PHQ8_ITEMS[i] for i in result['undetected_items']]}")
    print(f"{'='*60}")

    for item_id, sym in sorted(result["detected_symptoms"].items()):
        print(f"\n  PHQ-8 Item {item_id}: {sym['symptom_name']}")
        print(f"    Confidence  : {sym['confidence']}")
        print(f"    Hit Count   : {sym['hit_count']} hits in "
              f"{sym['unique_chunks']} chunks")
        print(f"    Max Score   : {sym['max_score']}")
        print(f"    Node Types  : {sym['node_types_hit']}")
        print(f"    Matched Nodes:")
        for node in sym["matched_nodes"]:
            print(f"      - \"{node}\"")
        print(f"    Patient Evidence:")
        for evidence in sym["patient_evidence"]:
            print(f"      > {evidence}")


if __name__ == "__main__":
    test_id = "320"
    result = map_symptoms(test_id)
    print_symptom_report(result)
