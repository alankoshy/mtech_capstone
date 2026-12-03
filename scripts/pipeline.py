# Hybrid retrieval pipeline: BM25 + Dense + RRF + Graph Expansion + Cross-Encoder
import os
import re
import math

try:
    from data_loader import Candidate, CRITSample, create_synthetic_sample
    from metrics import evaluate_ranking
except ImportError:
    from scripts.data_loader import Candidate, CRITSample, create_synthetic_sample
    from scripts.metrics import evaluate_ranking

# Global variables so neural models load only once
_DENSE_MODEL = None
_CROSS_MODEL = None

def get_dense_model():
    global _DENSE_MODEL
    if _DENSE_MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
            _DENSE_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _DENSE_MODEL = False
    return _DENSE_MODEL if _DENSE_MODEL is not False else None

def get_cross_model():
    global _CROSS_MODEL
    if _CROSS_MODEL is None:
        try:
            from sentence_transformers import CrossEncoder
            _CROSS_MODEL = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception:
            _CROSS_MODEL = False
    return _CROSS_MODEL if _CROSS_MODEL is not False else None


# 1. Simple BM25 Lexical Ranker
class BM25Ranker:
    def __init__(self, corpus, k1=1.5, b=0.75):
        # corpus is a dict: {doc_id: text}
        self.k1 = k1
        self.b = b
        self.doc_ids = list(corpus.keys())
        self.doc_tokens = {}
        for doc_id, text in corpus.items():
            self.doc_tokens[doc_id] = re.findall(r"\w+", text.lower())

        self.doc_lens = {}
        for doc_id, tokens in self.doc_tokens.items():
            self.doc_lens[doc_id] = len(tokens)
        
        total_len = sum(self.doc_lens.values())
        self.avg_len = (total_len / len(self.doc_ids)) if self.doc_ids else 1.0

        # Compute document frequencies for each word
        self.df = {}
        for tokens in self.doc_tokens.values():
            for word in set(tokens):
                self.df[word] = self.df.get(word, 0) + 1

    def score(self, query):
        q_words = re.findall(r"\w+", query.lower())
        N = len(self.doc_ids)
        scores = []

        for doc_id in self.doc_ids:
            tokens = self.doc_tokens[doc_id]
            doc_len = self.doc_lens[doc_id]
            s = 0.0
            for word in q_words:
                if word in self.df:
                    tf = tokens.count(word)
                    df = self.df[word]
                    idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
                    denom = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_len))
                    s += idf * (tf * (self.k1 + 1)) / (denom if denom > 0 else 1.0)
            scores.append((doc_id, s))

        # Sort highest score first
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores


# 2. Dense Dual-Encoder
class DenseEncoder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = get_dense_model()

    def rank(self, query, candidates):
        c_ids = list(candidates.keys())
        texts = [candidates[cid].text for cid in c_ids]

        if self.model is not None:
            import numpy as np
            q_emb = self.model.encode([query], normalize_embeddings=True)[0]
            c_embs = self.model.encode(texts, normalize_embeddings=True)
            sims = np.dot(c_embs, q_emb)
            scores = [(cid, float(sims[i])) for i, cid in enumerate(c_ids)]
        else:
            # Fallback word overlap if model is missing
            q_words = set(re.findall(r"\w+", query.lower()))
            scores = []
            for cid, txt in zip(c_ids, texts):
                c_words = set(re.findall(r"\w+", txt.lower()))
                sim = len(q_words & c_words) / (math.sqrt(len(q_words) * len(c_words)) + 1e-6) if q_words and c_words else 0.0
                scores.append((cid, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores


# 3. Cross-Encoder Re-ranker
class HFCrossEncoder:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = get_cross_model()

    def predict(self, pairs):
        if not pairs:
            return []
        if self.model is not None:
            scores = self.model.predict(pairs)
            return [float(s) for s in scores]

        # Fallback word overlap
        scores = []
        for q, doc in pairs:
            qw = set(re.findall(r"\w+", q.lower()))
            dw = set(re.findall(r"\w+", doc.lower()))
            sim = len(qw & dw) / (math.sqrt(len(qw) * len(dw)) + 1e-6) if qw and dw else 0.0
            scores.append(sim)
        return scores


# 4. Proposed Cascaded Hybrid Pipeline
class CascadedRetrievalPipeline:
    def __init__(
        self,
        k0=60,
        seed_k=2,
        alpha=0.7,
        anchor_weight=0.25,
        cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        use_lexical=True,
        use_graph_expansion=True,
        use_reranker=True
    ):
        self.k0 = k0
        self.seed_k = seed_k
        self.alpha = alpha
        self.anchor_weight = anchor_weight
        self.use_lexical = use_lexical
        self.use_graph_expansion = use_graph_expansion
        self.use_reranker = use_reranker
        self.dense_encoder = DenseEncoder()
        self.cross_encoder = HFCrossEncoder(cross_encoder_model) if use_reranker else None

    def check_figure_mention(self, cid, query):
        # Check if the figure/table name is directly mentioned in the question
        q = query.lower()
        name = str(cid).lower().strip()
        if name in q:
            return True
        # Check for slight variations (e.g. "Figure 1" vs "Figure1" or "Fig. 1")
        for word in ["figure", "fig", "image", "table"]:
            if name.startswith(word):
                num = name[len(word):].strip()
                if num:
                    patterns = [f"{word} {num}", f"{word}{num}"]
                    if word in ["fig", "figure"]:
                        patterns.extend([f"fig {num}", f"fig. {num}", f"figure {num}", f"figure{num}"])
                    for p in patterns:
                        if re.search(rf"\b{re.escape(p)}\b", q):
                            return True
        return False

    def stage1_hybrid_retrieve(self, sample):
        sparse_ranks = {}
        if self.use_lexical:
            corpus = {}
            for cid, cand in sample.candidates.items():
                if cand.text:
                    corpus[cid] = cand.text
            bm25 = BM25Ranker(corpus)
            bm25_res = bm25.score(sample.query_text)
            for rank, (cid, _) in enumerate(bm25_res, start=1):
                sparse_ranks[cid] = rank

        dense_res = self.dense_encoder.rank(sample.query_text, sample.candidates)
        dense_ranks = {}
        for rank, (cid, _) in enumerate(dense_res, start=1):
            dense_ranks[cid] = rank

        # Combine sparse and dense ranks using RRF
        rrf_scores = {}
        total_cands = len(sample.candidates)
        for cid in sample.candidates:
            s_score = 0.0
            if cid in sparse_ranks:
                s_score = 1.0 / (self.k0 + sparse_ranks[cid])
            d_rank = dense_ranks.get(cid, total_cands)
            d_score = 1.0 / (self.k0 + d_rank)
            rrf_scores[cid] = s_score + d_score

        sorted_cands = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        seeds = sorted_cands[:self.seed_k]

        # 1-hop graph neighbor expansion from seeds
        shortlist = set(seeds)
        if self.use_graph_expansion:
            for s in seeds:
                for n in sample.candidates[s].neighbors:
                    if n in sample.candidates:
                        shortlist.add(n)

        shortlist_ids = [cid for cid in sorted_cands if cid in shortlist]
        return shortlist_ids, rrf_scores

    def stage2_rerank(self, query, shortlist_ids, candidates, rrf_scores=None):
        if not shortlist_ids:
            return []
        if not self.use_reranker or self.cross_encoder is None:
            return [(cid, 1.0) for cid in shortlist_ids]

        pairs = []
        for cid in shortlist_ids:
            pairs.append((query, candidates[cid].text))
        raw_scores = self.cross_encoder.predict(pairs)

        # Sigmoid normalization for cross-encoder logits
        norm_cross = []
        for s in raw_scores:
            val = max(-15.0, min(15.0, s))
            sig = 1.0 / (1.0 + math.exp(-val))
            norm_cross.append(sig)

        # Min-max normalize Stage 1 RRF scores across the shortlist
        norm_rrf = []
        if rrf_scores and len(shortlist_ids) > 1:
            shortlist_rrf = [rrf_scores.get(cid, 0.0) for cid in shortlist_ids]
            min_r = min(shortlist_rrf)
            max_r = max(shortlist_rrf)
            denom = max_r - min_r if max_r > min_r else 1.0
            for r in shortlist_rrf:
                norm_rrf.append((r - min_r) / denom)
        else:
            norm_rrf = [1.0] * len(shortlist_ids)

        reranked = []
        for i, cid in enumerate(shortlist_ids):
            score = self.alpha * norm_cross[i] + (1.0 - self.alpha) * norm_rrf[i]

            has_edge = False
            for n in candidates[cid].neighbors:
                if n in shortlist_ids:
                    has_edge = True
                    break
            if has_edge:
                score += 0.1

            if self.check_figure_mention(cid, query):
                score += self.anchor_weight

            reranked.append((cid, score))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked

    def run(self, sample):
        shortlist, rrf_scores = self.stage1_hybrid_retrieve(sample)
        reranked = self.stage2_rerank(sample.query_text, shortlist, sample.candidates, rrf_scores=rrf_scores)

        reranked_ids = [cid for cid, _ in reranked]
        seen = set(reranked_ids)
        remaining = [cid for cid in sample.candidates if cid not in seen]
        return reranked_ids + remaining


if __name__ == "__main__":
    sample = create_synthetic_sample()
    my_pipeline = CascadedRetrievalPipeline(k0=60, seed_k=2)

    result_ids = my_pipeline.run(sample)
    metrics = evaluate_ranking(result_ids, sample.ground_truth_ids, ks=[1, 2, 3])

    print("Ranked IDs:", result_ids)
    print("Ground Truth:", sample.ground_truth_ids)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    assert result_ids[0] in sample.ground_truth_ids
    print("pipeline.py checks passed.")
