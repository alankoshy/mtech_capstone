# Run benchmarks across scientific_paper, natural_image, and video splits
import time
from data_loader import load_crit_dataset
from metrics import evaluate_ranking
from pipeline import BM25Ranker, DenseEncoder, HFCrossEncoder, CascadedRetrievalPipeline
from run_experiments import run_baseline_bm25, run_baseline_dense, run_baseline_dense_crossencoder

def run_domain_benchmark(domain_name, limit=None, k=2):
    print(f"\n{'='*75}")
    print(f"LOADING DOMAIN: {domain_name}...")
    samples = load_crit_dataset("KU-MIIL/CRIT", benchmark_name=domain_name)
    if limit:
        samples = samples[:limit]
    n = len(samples)
    print(f"EVALUATING {n} SAMPLES FOR DOMAIN: {domain_name}")
    print(f"{'='*75}")

    methods = {
        "Baseline 1 (BM25 Lexical)": run_baseline_bm25,
        "Baseline 2 (Dense-Only Dual-Encoder)": run_baseline_dense,
        "Baseline 3 (Dense + Cross-Encoder)": run_baseline_dense_crossencoder,
        "Proposed Cascaded Hybrid Method": CascadedRetrievalPipeline(k0=60, seed_k=2).run
    }

    results = {m: {"Recall@k": 0.0, "MRR": 0.0, "nDCG@k": 0.0} for m in methods}

    t0 = time.time()
    for i, sample in enumerate(samples):
        if (i + 1) % 50 == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            print(f"  [{domain_name}] Evaluated {i+1}/{n} samples ({elapsed:.1f}s)...")
        for name, func in methods.items():
            ranking = func(sample)
            m = evaluate_ranking(ranking, sample.ground_truth_ids, ks=[k])
            results[name]["Recall@k"] += m[f"Recall@{k}"] / n
            results[name]["MRR"] += m["MRR"] / n
            results[name]["nDCG@k"] += m[f"nDCG@{k}"] / n

    print(f"\n--- Results for {domain_name} ({n} samples) ---")
    print(f"{'Method':<38} | {f'Recall@{k}':<10} | {'MRR':<8} | {f'nDCG@{k}':<8}")
    print("-" * 75)
    for name, metrics in results.items():
        print(f"{name:<38} | {metrics['Recall@k']:<10.4f} | {metrics['MRR']:<8.4f} | {metrics['nDCG@k']:<8.4f}")
    print("=" * 75)
    return results

if __name__ == "__main__":
    domains = ["scientific_paper", "video", "natural_image"]
    all_domain_results = {}
    
    for d in domains:
        all_domain_results[d] = run_domain_benchmark(d, k=2)

    print("\n\n" + "#"*75)
    print("FINAL SUMMARY ACROSS ALL 3 BENCHMARKS")
    print("#"*75)
    for d, res in all_domain_results.items():
        print(f"\nDOMAIN: {d.upper()}")
        for m, scores in res.items():
            print(f"  {m:<38} | Recall@2: {scores['Recall@k']:.4f} | MRR: {scores['MRR']:.4f} | nDCG@2: {scores['nDCG@k']:.4f}")
