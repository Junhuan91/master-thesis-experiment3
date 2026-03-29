# grid_search.py
import json, os
import pandas as pd
import wandb
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from severity_experiment_system import score_participant

# ───────── Config ─────────
SUBSETS        = ["train", "dev"]
SIM_THRESHOLDS = [0.50, 0.55, 0.58, 0.60, 0.62]
DEP_THRESHOLDS = [7, 8, 9, 10, 11]
OUTPUT_DIR     = "results_grid_search/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

labels = pd.read_csv("meta_info_clean.csv")

# ───────── Resume Support ─────────
results_path = os.path.join(OUTPUT_DIR, "grid_search_results.csv")
if os.path.exists(results_path):
    existing_df = pd.read_csv(results_path)
    done_combos = set(zip(
        existing_df["sim_thresh"].astype(str),
        existing_df["dep_thresh"].astype(str),
        existing_df["subset"]
    ))
    all_results = existing_df.to_dict("records")
    print(f"▶ Resuming — {len(done_combos)} combos already done\n")
else:
    done_combos, all_results = set(), []

# ───────── Core Eval ─────────
def run_eval(subset, sim_thresh, dep_thresh):
    eval_ids = labels[labels["subset"] == subset]["participant"].astype(str).tolist()
    summary = []

    for pid in eval_ids:
        try:
            result = score_participant(pid,
                                       similarity_threshold=sim_thresh,
                                       depression_threshold=dep_thresh)
            if result is None:
                continue
            true_label = int(labels[labels["participant"] == int(pid)]["target"].values[0])
            pred_score = result["total_score"]
            pred_label = 1 if pred_score >= dep_thresh else 0
            summary.append({
                "participant_id": pid,
                "true_label": true_label,
                "predicted_score": pred_score,
                "predicted_label": pred_label,
            })
        except Exception as e:
            print(f"  ⚠️ Error {pid}: {e}")

    t = [s["true_label"]      for s in summary]
    p = [s["predicted_label"] for s in summary]

    tp = sum(1 for a, b in zip(t, p) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(t, p) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(t, p) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(t, p) if a == 1 and b == 0)

    return {
        "subset":       subset,
        "sim_thresh":   sim_thresh,
        "dep_thresh":   dep_thresh,
        "n":            len(summary),
        "accuracy":     accuracy_score(t, p),
        "f1":           f1_score(t, p, zero_division=0),
        "precision":    precision_score(t, p, zero_division=0),
        "recall":       recall_score(t, p, zero_division=0),
        "macro_f1":     f1_score(t, p, average="macro", zero_division=0),
        "macro_recall": recall_score(t, p, average="macro", zero_division=0),
        "macro_pre":    precision_score(t, p, average="macro", zero_division=0),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }

# ───────── Grid Search ─────────
total = len(SIM_THRESHOLDS) * len(DEP_THRESHOLDS)
run_idx = 0

for sim_thresh in SIM_THRESHOLDS:
    for dep_thresh in DEP_THRESHOLDS:
        run_idx += 1
        run_name = f"sim{sim_thresh}_dep{dep_thresh}"
        print(f"\n{'='*60}")
        print(f"▶ [{run_idx}/{total}] {run_name}")
        print(f"{'='*60}")

        wandb.init(
            project="rag-project_grid_search",
            name=run_name,
            config={"sim_thresh": sim_thresh, "dep_thresh": dep_thresh,
                    "model": "mistralai/Mistral-7B-Instruct-v0.3",
                    "embed_model": "BAAI/bge-large-en-v1.5",
                    "top_k": 20, "segment_words": 1200}
        )

        for subset in SUBSETS:
            key = (str(sim_thresh), str(dep_thresh), subset)
            if key in done_combos:
                print(f"  ⏭ Skip [{subset}] — already done")
                continue

            print(f"\n  → Evaluating [{subset}] ...")
            m = run_eval(subset, sim_thresh, dep_thresh)
            all_results.append(m)
            done_combos.add(key)

            print(f"    Accuracy    : {m['accuracy']*100:.1f}%")
            print(f"    F1          : {m['f1']:.3f}")
            print(f"    Macro-F1    : {m['macro_f1']:.3f}")
            print(f"    Macro-Recall: {m['macro_recall']:.3f}")
            print(f"    CM → TP:{m['tp']} TN:{m['tn']} FP:{m['fp']} FN:{m['fn']}")

            wandb.log({
                f"{subset}/accuracy":     m["accuracy"],
                f"{subset}/f1":           m["f1"],
                f"{subset}/macro_f1":     m["macro_f1"],
                f"{subset}/macro_recall": m["macro_recall"],
                f"{subset}/macro_pre":    m["macro_pre"],
                f"{subset}/precision":    m["precision"],
                f"{subset}/recall":       m["recall"],
                f"{subset}/tp": m["tp"], f"{subset}/tn": m["tn"],
                f"{subset}/fp": m["fp"], f"{subset}/fn": m["fn"],
            })

            # ✅ 每个subset跑完立刻保存，防止再次中断丢失进度
            pd.DataFrame(all_results).to_csv(results_path, index=False)

        wandb.finish()

# ───────── Final Report ─────────
df = pd.DataFrame(all_results)
df.to_csv(results_path, index=False)
print(f"\n✅ Grid search complete! Saved to {results_path}")

train_df = df[df["subset"] == "train"].copy()
dev_df   = df[df["subset"] == "dev"].copy()

best_train = train_df.loc[train_df["macro_f1"].idxmax()]
best_dev   = dev_df.loc[dev_df["macro_f1"].idxmax()]

def print_best(label, row):
    print(f"\n🏆 Best on {label} (by Macro-F1):")
    print(f"   sim_thresh   = {row['sim_thresh']}")
    print(f"   dep_thresh   = {row['dep_thresh']}")
    print(f"   Accuracy     = {row['accuracy']*100:.1f}%")
    print(f"   F1           = {row['f1']:.3f}")
    print(f"   Macro-F1     = {row['macro_f1']:.3f}")
    print(f"   Macro-Recall = {row['macro_recall']:.3f}")
    print(f"   CM → TP:{int(row['tp'])} TN:{int(row['tn'])} FP:{int(row['fp'])} FN:{int(row['fn'])}")

print_best("Train", best_train)
print_best("Dev",   best_dev)

print("\n💡 Decision Guide:")
print("   → If best Train == best Dev params: use that config for Test ✅")
print("   → If different: ALWAYS use best Dev params for Test (avoids overfitting to Train)")
