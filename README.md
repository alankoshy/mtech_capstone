# Document/Region Ranking for Question-Grounded Evidence Retrieval

Capstone project implementing a two-stage hybrid retrieval and re-ranking pipeline (BM25 + dense embeddings + RRF + 1-hop graph expansion + cross-encoder re-ranking) on the `KU-MIIL/CRIT` benchmark.

## Project Structure

- `scripts/` - dataset loader, retrieval pipeline, metrics, and experiment runners
  - `data_loader.py` - CRIT dataset parsing and entity-bridged graph construction
  - `pipeline.py` - `BM25Ranker`, `DenseEncoder`, `HFCrossEncoder`, and `CascadedRetrievalPipeline`
  - `metrics.py` - Recall@k, MRR, and nDCG@k evaluation
  - `run_experiments.py` - single-domain baseline and ablation runner
  - `run_all_benchmarks.py` - benchmark runner across `scientific_paper`, `video`, and `natural_image`
- `documents/` - LaTeX report (`main.tex`, `main.pdf`) and references (`references.bib`)
- `presentation/` - slide deck (`presentation.tex`, `presentation.pdf`)
- `requirements.txt` & `Dockerfile` - environment setup

## Setup

```bash
pip install -r requirements.txt
```

## Running Benchmarks

Run the scientific paper benchmark (main comparison):

```bash
python scripts/run_experiments.py KU-MIIL/CRIT
```

Run both main comparison and ablation study on a split (e.g. `scientific_paper`, `video`, or `natural_image`):

```bash
python scripts/run_experiments.py KU-MIIL/CRIT 383 scientific_paper --both
```

Run across all three domains:

```bash
python scripts/run_all_benchmarks.py
```

## Docker

```bash
docker build -t crit-retrieval .
docker run --rm crit-retrieval
```
