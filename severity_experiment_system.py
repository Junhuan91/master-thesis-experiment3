# severity_experiment_final.py
import os, re, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from symptom_mapper_system import map_symptoms, PHQ8_ITEMS

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
TRANSCRIPT_DIR = "participant_transcripts_clean/"
OUTPUT_DIR = "results/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_EVIDENCE = 20
MAX_WORDS_PER_SEGMENT = 1200

print("Loading Mistral model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
llm_pipeline = pipeline(
    "text-generation", model=model, tokenizer=tokenizer,
    max_new_tokens=1200, temperature=0.0, do_sample=False, return_full_text=False
)
print("✅ Mistral loaded.\n")

SYSTEM_PROMPT = (
    "You are a clinical assistant trained in PHQ-8 depression screening. "
    "Carefully analyze the patient transcript and retrieved evidence to assign "
    "severity scores for each PHQ-8 symptom. "
    "Base decisions on evidence — do not hallucinate. Think step by step."
)

def build_prompt(transcript_segment, evidence):
    return f"""[INST] {SYSTEM_PROMPT}

You are given:
1. A patient interview transcript segment (PRIMARY — always prioritise this)
2. Retrieved RAG evidence per symptom (SUPPORTING — use as structured hint)

--- TRANSCRIPT START ---
{transcript_segment}
--- TRANSCRIPT END ---

--- RAG EVIDENCE START ---
{evidence}
--- RAG EVIDENCE END ---

Instructions:
- Prioritise the transcript as your primary source.
- Use RAG evidence as a structured hint to guide your attention.
- If transcript clearly shows a symptom but RAG Confidence is NONE → still score it.
- If RAG Confidence is HIGH but transcript does not support it → be cautious.
- If there is truly no evidence in either source → severity MUST be 0.
- When uncertain between 0 and 1, prefer 1 (mild) over 0.
- A PHQ-8 clinical interview often reveals subtle symptoms — do not dismiss mild signals.

Severity scale:
0 = Not present
1 = Mild / Occasional
2 = Moderate / More than half the days
3 = Severe / Nearly every day

Respond ONLY with valid JSON in this exact format:
{{
"symptoms": {{
"1": {{"name": "Anhedonia", "severity": 0, "reasoning": "..."}},
"2": {{"name": "Depressed Mood", "severity": 0, "reasoning": "..."}},
"3": {{"name": "Sleep Problems", "severity": 0, "reasoning": "..."}},
"4": {{"name": "Fatigue", "severity": 0, "reasoning": "..."}},
"5": {{"name": "Appetite Problems", "severity": 0, "reasoning": "..."}},
"6": {{"name": "Low Self-Worth", "severity": 0, "reasoning": "..."}},
"7": {{"name": "Concentration Problems", "severity": 0, "reasoning": "..."}},
"8": {{"name": "Psychomotor Problems", "severity": 0, "reasoning": "..."}}
}}
}}
[/INST]"""

def extract_rag_evidence(rag_result):
    lines = []
    for item_id, sym in rag_result["detected_symptoms"].items():
        name = sym["symptom_name"]
        confidence = sym.get("confidence", "LOW")
        lines.append(f"[{name}] (RAG Confidence: {confidence})")
        for txt in sym.get("patient_evidence", []):
            lines.append(f"  Patient: {txt.strip()}")
        for txt in sym.get("matched_nodes", []):
            lines.append(f"  Pattern: {txt.strip()}")
    for item_id in rag_result.get("undetected_items", []):
        name = PHQ8_ITEMS[item_id]
        lines.append(f"[{name}] (RAG Confidence: NONE — check transcript directly)")
    return "\n".join(lines)

def parse_output(text):
    text = re.sub(r"```(?:json)?|```", "", text).strip()
    json_match = re.search(r'\{[\s\S]*\}', text)
    if json_match:
        text = json_match.group(0)
    try:
        data = json.loads(text)
        results = {}
        for k, v in data["symptoms"].items():
            item_id = int(k)
            severity = max(0, min(3, int(v.get("severity", 0))))
            results[item_id] = {
                "symptom_name": v.get("name", PHQ8_ITEMS[item_id]),
                "severity": severity, "reasoning": v.get("reasoning", "")
            }
        return results
    except Exception:
        print("⚠️ Parse failed → return all 0")
        return {i: {"symptom_name": PHQ8_ITEMS[i], "severity": 0, "reasoning": ""} for i in range(1, 9)}

def split_transcript(text):
    words = text.split()
    segments = []
    step = MAX_WORDS_PER_SEGMENT - 200
    for i in range(0, len(words), step):
        seg = " ".join(words[i:i + MAX_WORDS_PER_SEGMENT])
        segments.append(seg)
        if i + MAX_WORDS_PER_SEGMENT >= len(words):
            break
    return segments

def get_risk_level(total):
    if total <= 4: return "Minimal"
    if total <= 9: return "Mild"
    if total <= 14: return "Moderate"
    if total <= 19: return "Moderately Severe"
    return "Severe"

def aggregate_scores(all_results):
    final = {}
    n = len(all_results)
    for i in range(1, 9):
        scores = [r[i]["severity"] for r in all_results]
        non_zero = [s for s in scores if s > 0]
        reasonings = [r[i]["reasoning"] for r in all_results if r[i]["severity"] > 0]
        if n == 1:
            final_score = scores[0]
        elif len(non_zero) == 0:
            final_score = 0
        else:
            final_score = max(scores)
        final[i] = {
            "symptom_name": PHQ8_ITEMS[i], "severity": final_score,
            "reasoning": reasonings[0] if reasonings else ""
        }
    return final

# ✅ 新增 similarity_threshold 和 depression_threshold 参数
def score_participant(participant_id: str,
                      similarity_threshold: float = 0.58,
                      depression_threshold: int = 8):
    path = os.path.join(TRANSCRIPT_DIR, f"{participant_id}.txt")
    if not os.path.exists(path):
        print("Transcript not found.")
        return None

    transcript = open(path, encoding="utf-8").read()

    print("Step 1: Running RAG retrieval...")
    rag_result = map_symptoms(participant_id, similarity_threshold=similarity_threshold)  # ✅ 传参
    evidence = extract_rag_evidence(rag_result)
    evidence = "\n".join(evidence.splitlines()[:MAX_EVIDENCE * 3])

    segments = split_transcript(transcript)
    print(f"  Segments: {len(segments)}")

    print("Step 2: Running Mistral reasoning...")
    all_results = []
    for seg_idx, seg in enumerate(segments):
        prompt = build_prompt(seg, evidence)
        output = llm_pipeline(prompt)[0]["generated_text"]
        raw_path = os.path.join(OUTPUT_DIR, f"{participant_id}_seg{seg_idx}_raw.txt")
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(output)
        parsed = parse_output(output)
        all_results.append(parsed)

    final = aggregate_scores(all_results)
    total = sum(v["severity"] for v in final.values())
    risk = get_risk_level(total)
    depressed = total >= depression_threshold  # ✅ 用传入的参数

    print(f"  PHQ-8 Total: {total}/24 → {risk}")
    return {
        "participant_id": participant_id,
        "item_scores": final,
        "total_score": total,
        "risk_level": risk,
        "binary_classification": {
            "label": "Depressed" if depressed else "Not Depressed",
            "threshold": depression_threshold,
            "depressed": depressed
        }
    }

if __name__ == "__main__":
    res = score_participant("320")
    print(json.dumps(res, indent=2))
