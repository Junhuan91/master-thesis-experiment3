# rag_only_experiment.py
# Ablation: RAG evidence only, NO transcript given to Mistral

import os, re, json, torch
import pandas as pd
import wandb
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from symptom_mapper_experiment import map_symptoms, PHQ8_ITEMS

# ───────── Config ─────────
MODEL_NAME           = "mistralai/Mistral-7B-Instruct-v0.3"
TRANSCRIPT_DIR       = "participant_transcripts_clean/"
OUTPUT_DIR           = "results_rag_only/"
DEPRESSION_THRESHOLD = 8
MAX_EVIDENCE         = 20
MAX_WORDS_PER_SEGMENT = 1200
SUBSET               = "test"

os.makedirs(OUTPUT_DIR, exist_ok=True)
labels = pd.read_csv("meta_info_clean.csv")

# ───────── Load Model ─────────
print("Loading Mistral model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
llm_pipeline = pipeline(
    "text-generation", model=model, tokenizer=tokenizer,
    max_new_tokens=1200, temperature=0.0, do_sample=False, return_full_text=False
)
print("✅ Mistral loaded.\n")

# ───────── W&B ─────────
wandb.init(
    project="rag-project_ablation",
    name="rag-only-test",
    config={
        "model": MODEL_NAME,
        "embed_model": "BAAI/bge-large-en-v1.5",
        "ablation": "RAG only — no transcript",
        "similarity_threshold": 0.50,
        "binary_threshold": DEPRESSION_THRESHOLD,
        "subset": SUBSET
    }
)

# ───────── Prompt ─────────
# ✅ Only difference: transcript section is empty
SYSTEM_PROMPT = (
    "You are a clinical assistant trained in PHQ-8 depression screening. "
    "Carefully analyze the retrieved evidence to assign severity scores for each PHQ-8 symptom. "
    "Base decisions on evidence — do not hallucinate. Think step by step."
)

def build_prompt_rag_only(evidence: str) -> str:
    return f"""[INST] {SYSTEM_PROMPT}

You are given retrieved RAG evidence per PHQ-8 symptom from a patient interview.
No transcript is provided — assess based on RAG evidence only.

--- RAG EVIDENCE START ---
{evidence}
--- RAG EVIDENCE END ---

Instructions:
- Assess each PHQ-8 symptom based solely on the RAG evidence above.
- If RAG Confidence is HIGH → likely present, score accordingly.
- If RAG Confidence is MEDIUM → score conservatively.
- If RAG Confidence is NONE → severity MUST be 0.
- If there is truly no evidence → severity MUST be 0.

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

# ───────── RAG Evidence Extractor (same as original) ─────────
def extract_rag_evidence(rag_result: dict) -> str:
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
        lines.append(f"[{name}] (RAG Confidence: NONE — not detected)")
    return "\n".join(lines)

# ───────── Parser (same as original) ─────────
def parse_output(text: str) -> dict:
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
                "severity": severity,
                "reasoning": v.get("reasoning", "")
            }
        return results
    except Exception:
        print("⚠️ Parse failed → return all 0")
        return {i: {"symptom_name": PHQ8_ITEMS[i], "severity": 0, "reasoning": ""} for i in range(1, 9)}

# ───────── Aggregation (same as original) ─────────
def aggregate_scores(all_results: list) -> dict:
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
            "symptom_name": PHQ8_ITEMS[i],
            "severity": final_score,
            "reasoning": reasonings[0] if reasonings else ""
        }
    return final

def get_risk_level(total: int) -> str:
    if total <= 4:  return "Minimal"
    if total <= 9:  return "Mild"
    if total <= 14: return "Moderate"
    if total <= 19: return "Moderately Severe"
    return "Severe"

# ───────── Core: RAG Only scoring ─────────
def score_participant_rag_only(participant_id: str):
    path = os.path.join(TRANSCRIPT_DIR, f"{participant_id}.txt")
    if not os.path.exists(path):
        print("Transcript not found.")
        return None

    # Step 1: RAG retrieval (same as original, sim=0.50 set in symptom_mapper)
    print("Step 1: Running RAG retrieval...")
    rag_result = map_symptoms(participant_id)
    evidence = extract_rag_evidence(rag_result)
    evidence = "\n".join(evidence.splitlines()[:MAX_EVIDENCE * 3])

    # Step 2: ✅ RAG only — single prompt, no transcript segments
    print("Step 2: Running Mistral reasoning (RAG only)...")
    prompt = build_prompt_rag_only(evidence)
    output = llm_pipeline(prompt)[0]["generated_text"]

    raw_path = os.path.join(OUTPUT_DIR, f"{participant_id}_raw.txt")
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(output)

    parsed = parse_output(output)
    # ✅ No segment aggregation needed — single inference
    final = {i: parsed[i] for i in range(1, 9)}
    total = sum(v["severity"] for v in final.values())
    risk = get_risk_level(total)
    depressed = total >= DEPRESSION_THRESHOLD

    print(f"  PHQ-8 Total: {total}/24 → {risk}")
    return {
        "participant_id": participant_id,
        "item_scores": final,
        "total_score": total,
        "risk_level": risk,
        "binary_classification": {
            "label": "Depressed" if depressed else "Not Depressed",
            "threshold": DEPRESSION_THRESHOLD,
            "depressed": depressed
        }
    }

# ───────── Evaluation Loop ─────────
eval_ids = labels[labels["subset"] == SUBSET]["participant"].astype(str).tolist()
print(f"Evaluating [{SUBSET}] set: {len(eval_ids)} participants\n")

summary = []
running_correct = 0

for idx, pid in enumerate(eval_ids):
    print(f"\n{'--'*50}")
    print(f"Processing participant {pid} ({idx+1}/{len(eval_ids)})...")
    try:
        result = score_participant_rag_only(pid)
        if result is None:
            continue

        true_label = int(labels[labels["participant"] == int(pid)]["target"].values[0])
        pred_score = result["total_score"]
        pred_label = 1 if pred_score >= DEPRESSION_THRESHOLD else 0
        pred_risk  = get_risk_level(pred_score)
        is_correct = (true_label == pred_label)
        if is_correct:
            running_correct += 1

        print(f"  Predicted PHQ-8 Score : {pred_score} / 24")
        print(f"  Predicted Label       : {pred_label} ({'Depressed' if pred_label==1 else 'Not Depressed'})")
        print(f"  True Label            : {true_label}")
        print(f"  Correct               : {'✅' if is_correct else '❌'}")

        wandb.log({
            "participant/id": int(pid),
            "participant/true_label": true_label,
            "participant/pred_score": pred_score,
            "participant/pred_label": pred_label,
            "participant/correct": int(is_correct),
            "participant/running_accuracy": running_correct / (idx + 1),
        })

        summary.append({
            "participant_id": pid, "true_label": true_label,
            "predicted_score": pred_score, "predicted_label": pred_label,
            "predicted_risk": pred_risk, "correct": is_correct
        })

        with open(os.path.join(OUTPUT_DIR, f"{pid}_result.json"), "w") as f:
            json.dump(result, f, indent=2)

    except Exception as e:
        print(f"  ⚠️ Error {pid}: {e}")
        continue

# ───────── Final Metrics ─────────
true_labels = [s["true_label"]      for s in summary]
pred_labels = [s["predicted_label"] for s in summary]

acc       = accuracy_score(true_labels, pred_labels)
f1        = f1_score(true_labels, pred_labels, zero_division=0)
macro_f1  = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
macro_rec = recall_score(true_labels, pred_labels, average="macro", zero_division=0)
macro_pre = precision_score(true_labels, pred_labels, average="macro", zero_division=0)
prec      = precision_score(true_labels, pred_labels, zero_division=0)
rec       = recall_score(true_labels, pred_labels, zero_division=0)

tp = sum(1 for t, p in zip(true_labels, pred_labels) if t==1 and p==1)
tn = sum(1 for t, p in zip(true_labels, pred_labels) if t==0 and p==0)
fp = sum(1 for t, p in zip(true_labels, pred_labels) if t==0 and p==1)
fn = sum(1 for t, p in zip(true_labels, pred_labels) if t==1 and p==0)

print(f"\n{'='*55}")
print(f" ABLATION: RAG ONLY — [{SUBSET}] SET")
print(f"{'='*55}")
print(f" Accuracy     : {acc*100:.1f}%")
print(f" F1           : {f1:.3f}")
print(f" Macro-F1     : {macro_f1:.3f}")
print(f" Macro-Recall : {macro_rec:.3f}")
print(f" Macro-Pre    : {macro_pre:.3f}")
print(f" Precision    : {prec:.3f}")
print(f" Recall       : {rec:.3f}")
print(f" CM → TP:{tp} TN:{tn} FP:{fp} FN:{fn}")

wandb.log({
    "final/accuracy": acc, "final/f1": f1,
    "final/macro_f1": macro_f1, "final/macro_recall": macro_rec,
    "final/macro_pre": macro_pre, "final/precision": prec, "final/recall": rec,
    "final/tp": tp, "final/tn": tn, "final/fp": fp, "final/fn": fn,
})
wandb.log({"confusion_matrix": wandb.plot.confusion_matrix(
    probs=None, y_true=true_labels, preds=pred_labels,
    class_names=["Not Depressed", "Depressed"]
)})

summary_path = os.path.join(OUTPUT_DIR, "summary_rag_only_test.json")
with open(summary_path, "w") as f:
    json.dump({"subset": SUBSET, "ablation": "RAG only",
               "accuracy": acc, "f1": f1, "macro_f1": macro_f1,
               "macro_recall": macro_rec, "details": summary}, f, indent=2)

print(f"\n✅ Done! Results saved to {summary_path}")
wandb.finish()
