
import json
import os
import pandas as pd
import wandb
from sklearn.metrics import (accuracy_score, f1_score,
                              precision_score, recall_score)
from severity_experiment_final import score_participant

OUTPUT_DIR = "results_test_last_test0.58/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

labels = pd.read_csv("meta_info_clean.csv")


wandb.init(
    project="rag-project_grid search",
    name=f"mistral-7b-test",
    config={
        "model":               "mistralai/Mistral-7B-Instruct-v0.3",
        "embed_model":         "BAAI/bge-large-en-v1.5",
        "chunk_size":          200,
        "chunk_overlap":       40,
        "similarity_threshold": 0.58,
        "top_k":               20,
        "binary_threshold":    8,
        "transcript_segment_words": 1200,  # ✅ 新增，记录transcript分段大小
        "subset":              "test"
    }
)

def score_to_binary(predicted_score: int, threshold: int = 8) -> int:
    return 1 if predicted_score >= threshold else 0

def get_risk_level(score: int) -> str:
    if score <= 4:    return "Minimal"
    elif score <= 9:  return "Mild"
    elif score <= 14: return "Moderate"
    elif score <= 19: return "Moderately Severe"
    else:             return "Severe"


SUBSET   = "test"
eval_ids = labels[labels["subset"] == SUBSET]["participant"].astype(str).tolist()
print(f"Evaluating [{SUBSET}] set: {len(eval_ids)} participants\n")


summary        = []
running_correct = 0

for idx, pid in enumerate(eval_ids):
    print(f"\n{'--'*50}")
    print(f"Processing participant {pid} ({idx+1}/{len(eval_ids)})...")

    try:
        result = score_participant(pid)

        true_label  = int(labels[labels["participant"] == int(pid)]["target"].values[0])
        pred_score  = result["total_score"]
        pred_label  = score_to_binary(pred_score)
        pred_risk   = get_risk_level(pred_score)
        is_correct  = (true_label == pred_label)
        if is_correct:
            running_correct += 1

        print(f"  Predicted PHQ-8 Score : {pred_score} / 24")
        print(f"  Predicted Risk Level  : {pred_risk}")
        print(f"  Predicted Label       : {pred_label} ({'Depressed' if pred_label==1 else 'Not Depressed'})")
        print(f"  True Label            : {true_label} ({'Depressed' if true_label==1 else 'Not Depressed'})")
        print(f"  Correct               : {'✅' if is_correct else '❌'}")







        wandb.log({
            "participant/id":            int(pid),
            "participant/true_label":    true_label,
            "participant/pred_score":    pred_score,
            "participant/pred_label":    pred_label,
            "participant/correct":       int(is_correct),
            "participant/running_accuracy": running_correct / (idx + 1),

            **{
                f"item_scores/item_{item_id}_{item['symptom_name'].replace(' ', '_')}":
                item["severity"]
                for item_id, item in result["item_scores"].items()
            }
        })

        summary.append({
            "participant_id":  pid,
            "subset":          SUBSET,
            "true_label":      true_label,
            "predicted_score": pred_score,
            "predicted_label": pred_label,
            "predicted_risk":  pred_risk,
            "correct":         is_correct
        })


        out_path = os.path.join(OUTPUT_DIR, f"{pid}_result.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

    except Exception as e:
        print(f" Error processing {pid}: {e}")
        wandb.log({"participant/error": 1, "participant/id": int(pid)})
        continue


true_labels = [s["true_label"]      for s in summary]
pred_labels = [s["predicted_label"] for s in summary]

acc  = accuracy_score(true_labels, pred_labels)
f1   = f1_score(true_labels, pred_labels, zero_division=0)
prec = precision_score(true_labels, pred_labels, zero_division=0)
rec  = recall_score(true_labels, pred_labels, zero_division=0)

# Macro (new)
macro_f1  = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
macro_rec = recall_score(true_labels, pred_labels, average='macro', zero_division=0)
macro_pre = precision_score(true_labels, pred_labels, average='macro', zero_division=0)

tp = sum(1 for t, p in zip(true_labels, pred_labels) if t==1 and p==1)
tn = sum(1 for t, p in zip(true_labels, pred_labels) if t==0 and p==0)
fp = sum(1 for t, p in zip(true_labels, pred_labels) if t==0 and p==1)
fn = sum(1 for t, p in zip(true_labels, pred_labels) if t==1 and p==0)

# PHQ-8 score distribution
score_dist = {"Minimal": 0, "Mild": 0, "Moderate": 0,
              "Moderately Severe": 0, "Severe": 0}
for s in summary:
    score_dist[s["predicted_risk"]] += 1

print(f"\n{'='*55}")
print(f"  EVALUATION RESULTS  [{SUBSET}] SET")
print(f"{'='*55}")
print(f"\n   Binary Classification")
print(f"  Accuracy  : {acc*100:.1f}%")
print(f"  F1 Score  : {f1:.3f}")
print(f"  Precision : {prec:.3f}")
print(f"  Recall    : {rec:.3f}")
print(f"  Macro-F1       : {macro_f1:.3f}")
print(f"  Macro-Recall   : {macro_rec:.3f}")
print(f"  Macro-Precision: {macro_pre:.3f}")
print(f"\n   PHQ-8 Score Distribution")
for level, count in score_dist.items():
    bar = "█" * count
    print(f"  {level:<20}: {count:>3}  {bar}")
print(f"\n   Confusion Matrix")
print(f"  TP: {tp}  TN: {tn}  FP: {fp}  FN: {fn}")


wandb.log({

    "final/accuracy":  acc,
    "final/f1":        f1,
    "final/precision": prec,
    "final/recall":    rec,
    # Macro
    "final/macro_f1":        macro_f1,
    "final/macro_recall":    macro_rec,
    "final/macro_precision": macro_pre,

    "final/true_positive":  tp,
    "final/true_negative":  tn,
    "final/false_positive": fp,
    "final/false_negative": fn,

    "score_dist/minimal":           score_dist["Minimal"],
    "score_dist/mild":              score_dist["Mild"],
    "score_dist/moderate":          score_dist["Moderate"],
    "score_dist/moderately_severe": score_dist["Moderately Severe"],
    "score_dist/severe":            score_dist["Severe"],
})

wandb.log({
    "confusion_matrix": wandb.plot.confusion_matrix(
        probs=None,
        y_true=true_labels,
        preds=pred_labels,
        class_names=["Not Depressed", "Depressed"]
    )
})


wandb.log({
    "pred_score_distribution": wandb.Histogram(
        [s["predicted_score"] for s in summary]
    )
})


wandb.log({
    "results_table": wandb.Table(
        columns=["Participant", "True", "Predicted Score",
                 "Predicted Label", "Risk Level", "Correct"],
        data=[
            [s["participant_id"], s["true_label"], s["predicted_score"],
             s["predicted_label"], s["predicted_risk"], s["correct"]]
            for s in summary
        ]
    )
})

summary_path = os.path.join(OUTPUT_DIR, f"summary_{SUBSET}.json")
with open(summary_path, "w") as f:
    json.dump({
        "subset":    SUBSET,
        "total":     len(summary),
        "accuracy":  acc,
        "f1":        f1,
        "precision": prec,
        "recall":    rec,
        "macro_f1":        macro_f1,
        "macro_recall":    macro_rec,
        "macro_precision": macro_pre,
        "details":   summary
    }, f, indent=2)

print(f"\n Summary saved to {summary_path}")
wandb.finish()
print(" W&B run completed!")
