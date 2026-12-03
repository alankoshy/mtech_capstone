# Evaluation metrics: Recall@k, MRR, nDCG@k
import math

def compute_recall_at_k(ranked_ids, ground_truth, k):
    if not ground_truth:
        return 0.0
    top_k = set(ranked_ids[:k])
    correct = len(top_k.intersection(ground_truth))
    return correct / len(ground_truth)

def compute_mrr(ranked_ids, ground_truth):
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in ground_truth:
            return 1.0 / rank
    return 0.0

def compute_ndcg_at_k(ranked_ids, ground_truth, k):
    if not ground_truth:
        return 0.0
    dcg = 0.0
    for rank, cid in enumerate(ranked_ids[:k], start=1):
        if cid in ground_truth:
            dcg += 1.0 / math.log2(rank + 1)
    
    # calculate ideal dcg
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(ground_truth), k) + 1))
    return (dcg / idcg) if idcg > 0 else 0.0

def evaluate_ranking(ranked_ids, ground_truth, ks=[1, 2, 5]):
    results = {}
    for k in ks:
        results[f"Recall@{k}"] = compute_recall_at_k(ranked_ids, ground_truth, k)
        results[f"nDCG@{k}"] = compute_ndcg_at_k(ranked_ids, ground_truth, k)
    results["MRR"] = compute_mrr(ranked_ids, ground_truth)
    return results

if __name__ == "__main__":
    gt = {"c1", "c3"}
    ranked = ["c2", "c1", "c4", "c3"]
    assert compute_recall_at_k(ranked, gt, 1) == 0.0
    assert compute_recall_at_k(ranked, gt, 2) == 0.5
    assert compute_recall_at_k(ranked, gt, 4) == 1.0
    assert compute_mrr(ranked, gt) == 0.5
    print("metrics.py checks passed.")
