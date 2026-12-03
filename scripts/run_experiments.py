# Script to run all baselines and proposed pipeline on CRIT benchmark
import sys

try:
    from data_loader import load_crit_dataset, create_synthetic_sample
    from metrics import evaluate_ranking
    from pipeline import BM25Ranker, DenseEncoder, HFCrossEncoder, CascadedRetrievalPipeline
except ImportError:
    from scripts.data_loader import load_crit_dataset, create_synthetic_sample
    from scripts.metrics import evaluate_ranking
    from scripts.pipeline import BM25Ranker, DenseEncoder, HFCrossEncoder, CascadedRetrievalPipeline

# Baseline 1: Pure BM25
def run_baseline_bm25(sample):
    corpus = {cid: c.text for cid, c in sample.candidates.items() if c.text}
    bm25 = BM25Ranker(corpus)
    scores = bm25.score(sample.query_text)
    ranked = [cid for cid, _ in scores]
    # add unranked candidates
    return ranked + [cid for cid in sample.candidates if cid not in ranked]

# Baseline 2: Dense bi-encoder only
def run_baseline_dense(sample):
    encoder = DenseEncoder()
    scores = encoder.rank(sample.query_text, sample.candidates)
    return [cid for cid, _ in scores]

# Baseline 3: Dense + Cross-Encoder
def run_baseline_dense_crossencoder(sample):
    encoder = DenseEncoder()
    dense_scores = encoder.rank(sample.query_text, sample.candidates)
    top_cands = [cid for cid, _ in dense_scores[:10]]
    
    cross_encoder = HFCrossEncoder()
    pairs = [(sample.query_text, sample.candidates[cid].text) for cid in top_cands]
    cross_scores = cross_encoder.predict(pairs)
    
    reranked = sorted(zip(top_cands, cross_scores), key=lambda x: x[1], reverse=True)
    reranked_ids = [cid for cid, _ in reranked]
    remaining = [cid for cid, _ in dense_scores if cid not in set(reranked_ids)]
    return reranked_ids + remaining

# Main benchmark comparison
def run_benchmark(samples, k=2):
    methods = {
        "Baseline 1 (BM25 Lexical)": run_baseline_bm25,
        "Baseline 2 (Dense-Only Dual-Encoder)": run_baseline_dense,
        "Baseline 3 (Dense + Cross-Encoder)": run_baseline_dense_crossencoder,
        "Proposed Cascaded Hybrid Method": CascadedRetrievalPipeline(k0=60, seed_k=2).run
    }

    results = {m: {"Recall@k": 0.0, "MRR": 0.0, "nDCG@k": 0.0} for m in methods}
    n = len(samples)

    for i, sample in enumerate(samples):
        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"  [Main Benchmark] Evaluated {i+1}/{n} samples...")
        for name, func in methods.items():
            ranking = func(sample)
            m = evaluate_ranking(ranking, sample.ground_truth_ids, ks=[k])
            results[name]["Recall@k"] += m[f"Recall@{k}"] / n
            results[name]["MRR"] += m["MRR"] / n
            results[name]["nDCG@k"] += m[f"nDCG@{k}"] / n

    print("\n" + "=" * 75)
    print(f"{'Method':<38} | {f'Recall@{k}':<10} | {'MRR':<8} | {f'nDCG@{k}':<8}")
    print("-" * 75)
    for name, metrics in results.items():
        print(f"{name:<38} | {metrics['Recall@k']:<10.4f} | {metrics['MRR']:<8.4f} | {metrics['nDCG@k']:<8.4f}")
    print("=" * 75 + "\n")
    return results

# Ablation study comparison
def run_ablation_benchmark(samples, k=2):
    configs = {
        "Full Model": CascadedRetrievalPipeline(k0=60, seed_k=2).run,
        "Without Lexical (Dense-only Stage 1)": CascadedRetrievalPipeline(k0=60, seed_k=2, use_lexical=False).run,
        "Without Graph Expansion (Seeds only)": CascadedRetrievalPipeline(k0=60, seed_k=2, use_graph_expansion=False).run,
        "Without Stage 2 Re-ranking": CascadedRetrievalPipeline(k0=60, seed_k=2, use_reranker=False).run,
    }

    results = {c: {"Recall@k": 0.0, "MRR": 0.0, "nDCG@k": 0.0} for c in configs}
    n = len(samples)

    for i, sample in enumerate(samples):
        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"  [Ablation Study] Evaluated {i+1}/{n} samples...")
        for name, func in configs.items():
            ranking = func(sample)
            m = evaluate_ranking(ranking, sample.ground_truth_ids, ks=[k])
            results[name]["Recall@k"] += m[f"Recall@{k}"] / n
            results[name]["MRR"] += m["MRR"] / n
            results[name]["nDCG@k"] += m[f"nDCG@{k}"] / n

    print("\n" + "=" * 75)
    print("Ablation Study Results")
    print(f"{'Configuration':<38} | {f'Recall@{k}':<10} | {'MRR':<8} | {f'nDCG@{k}':<8}")
    print("-" * 75)
    for name, metrics in results.items():
        print(f"{name:<38} | {metrics['Recall@k']:<10.4f} | {metrics['MRR']:<8.4f} | {metrics['nDCG@k']:<8.4f}")
    print("=" * 75 + "\n")
    return results

if __name__ == "__main__":
    is_ablation = "--ablation" in sys.argv
    is_both = "--both" in sys.argv
    clean_args = [a for a in sys.argv[1:] if a not in ("--ablation", "--both")]
    dataset_name = clean_args[0] if len(clean_args) > 0 else None

    if dataset_name:
        limit = int(clean_args[1]) if len(clean_args) > 1 and clean_args[1].isdigit() else None
        benchmark_name = clean_args[2] if len(clean_args) > 2 else "scientific_paper"
        print(f"Loading dataset: {dataset_name} ({benchmark_name})...")
        samples = load_crit_dataset(dataset_name, benchmark_name=benchmark_name)
        if limit:
            print(f"Using first {limit} samples...")
            samples = samples[:limit]
        print(f"Evaluating {len(samples)} samples on CRIT benchmark:")
    else:
        print("No dataset path provided, running sample check:")
        samples = [create_synthetic_sample()]

    if is_both:
        run_benchmark(samples, k=2)
        run_ablation_benchmark(samples, k=2)
    elif is_ablation:
        run_ablation_benchmark(samples, k=2)
    else:
        run_benchmark(samples, k=2)
