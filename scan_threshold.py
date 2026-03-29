import json
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

with open("results_llama/summary_dev.json") as f:
    data = json.load(f)

summary = data["details"]

def score_to_binary(predicted_score, threshold=8):
    return 1 if predicted_score >= threshold else 0

true_labels = [s["true_label"] for s in summary]

print(f"{'Threshold':<12} {'Accuracy':<12} {'F1':<10} {'Precision':<12} {'Recall':<10} {'TP':<6} {'FP':<6} {'FN':<6} {'TN'}")

best_f1, best_t = 0, 10
for t in range(3, 15):
    preds_t = [score_to_binary(s["predicted_score"], threshold=t) for s in summary]
    acc_t  = accuracy_score(true_labels, preds_t)
    f1_t   = f1_score(true_labels, preds_t, zero_division=0)
    prec_t = precision_score(true_labels, preds_t, zero_division=0)
    rec_t  = recall_score(true_labels, preds_t, zero_division=0)
    tp_t = sum(1 for t1, p1 in zip(true_labels, preds_t) if t1==1 and p1==1)
    fp_t = sum(1 for t1, p1 in zip(true_labels, preds_t) if t1==0 and p1==1)
    fn_t = sum(1 for t1, p1 in zip(true_labels, preds_t) if t1==1 and p1==0)
    tn_t = sum(1 for t1, p1 in zip(true_labels, preds_t) if t1==0 and p1==0)
    marker = " ← best F1" if f1_t > best_f1 else ""
    print(f"  t={t:<9} {acc_t:.3f}       {f1_t:.3f}     {prec_t:.3f}        {rec_t:.3f}     {tp_t:<6}{fp_t:<6}{fn_t:<6}{tn_t}{marker}")
    if f1_t > best_f1:
        best_f1, best_t = f1_t, t

print(f"\n  ✅ Best threshold: {best_t}  (F1={best_f1:.3f})")
