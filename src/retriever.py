from __future__ import annotations
import re
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi


# ── Sentence encoder (loaded once, shared across calls) ───────────────────────
@lru_cache(maxsize=1)
def _get_sentence_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


@dataclass
class RankedDoc:
    rank: int
    title: str
    text: str
    score: float


def tokenize(text: str) -> list[str]:
    return text.lower().split()


def bm25_rank(question: str, docs: list[dict]) -> list[RankedDoc]:
    if not docs:
        return []
    corpus = [tokenize(d["title"] + " " + d["text"]) for d in docs]
    bm25 = BM25Okapi(corpus)
    query_tokens = tokenize(question)
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(
        zip(range(len(docs)), docs, scores),
        key=lambda x: x[2], reverse=True,
    )
    return [RankedDoc(rank=r, title=doc["title"], text=doc["text"], score=float(s))
            for r, (_, doc, s) in enumerate(ranked)]


def get_top_k_docs(question: str, docs: list[dict], k: int) -> list[dict]:
    ranked = bm25_rank(question, docs)
    return [{"title": r.title, "text": r.text, "score": r.score} for r in ranked[:k]]


# ── Named-entity count (capitalized words not at sentence start) ──────────────
_STOP_WORDS = {"what", "who", "where", "when", "why", "which", "how", "is", "are",
               "was", "were", "did", "do", "does", "the", "a", "an", "in", "of",
               "and", "or", "to", "for", "with", "on", "at", "from", "by"}

def count_named_entities(question: str) -> int:
    words = question.split()
    # Count words that are capitalised and not the first word
    count = 0
    for i, w in enumerate(words):
        clean = w.strip("?.,!;:")
        if i > 0 and clean and clean[0].isupper() and clean.lower() not in _STOP_WORDS:
            count += 1
    return count


def extract_bm25_features(question: str, docs: list[dict]) -> dict[str, float]:
    if not docs:
        return {k: 0.0 for k in _feature_keys()}

    ranked = bm25_rank(question, docs)
    scores = np.array([r.score for r in ranked], dtype=np.float32)
    n = len(scores)

    # softmax
    shifted = scores - scores.max()
    exp_s = np.exp(np.clip(shifted, -20, 0))
    prob = exp_s / (exp_s.sum() + 1e-12)

    gap_1_2 = float(scores[0] - scores[1]) if n >= 2 else 0.0
    gap_1_3 = float(scores[0] - scores[2]) if n >= 3 else gap_1_2
    gap_1_5 = float(scores[0] - scores[4]) if n >= 5 else gap_1_2

    entropy = float(-(prob * np.log(prob + 1e-12)).sum())

    # query surface features
    q_lower  = question.lower()
    q_words  = question.split()
    q_tokens = set(tokenize(question))
    wh_words = {"what", "who", "where", "when", "why", "which", "how"}
    comparison_words = {"both", "same", "differ", "compare", "similar", "common",
                        "also", "either", "neither"}
    ne_count = count_named_entities(question)

    # token overlap between query and top-k docs
    def overlap_ratio(k: int) -> float:
        doc_tokens: set[str] = set()
        for r in ranked[:k]:
            doc_tokens.update(tokenize(r.title + " " + r.text))
        inter = len(q_tokens & doc_tokens)
        return inter / max(len(q_tokens), 1)

    ov1  = overlap_ratio(1)
    ov3  = overlap_ratio(3)
    ov5  = overlap_ratio(5)
    ov10 = overlap_ratio(min(10, n))

    # does the top-1 title appear in question?
    top1_title_in_q = float(ranked[0].title.lower() in q_lower) if ranked else 0.0

    # score spread
    score_range = float(scores[0] - scores[-1]) if n > 1 else 0.0
    score_cv    = float(scores.std() / (scores.mean() + 1e-9))

    # question type one-hot
    is_comparison = float(any(w in q_lower for w in comparison_words))
    has_wh = float(any(w in q_lower.split() for w in wh_words))
    is_who = float("who" in q_lower.split() or "whose" in q_lower.split())
    is_where = float("where" in q_lower.split())
    is_when = float("when" in q_lower.split())

    return {
        # query length
        "q_len_words":      float(len(q_words)),
        "q_len_chars":      float(len(question)),
        "q_ne_count":       float(ne_count),
        "q_ne_ratio":       float(ne_count / max(len(q_words), 1)),
        "has_wh_word":      has_wh,
        "is_who":           is_who,
        "is_where":         is_where,
        "is_when":          is_when,
        "is_comparison":    is_comparison,
        # bm25 scores
        "bm25_top1":        float(scores[0]),
        "bm25_top3_mean":   float(scores[:3].mean()) if n >= 3 else float(scores.mean()),
        "bm25_top5_mean":   float(scores[:5].mean()) if n >= 5 else float(scores.mean()),
        "bm25_top10_mean":  float(scores.mean()),
        "bm25_gap_1_2":     gap_1_2,
        "bm25_gap_1_3":     gap_1_3,
        "bm25_gap_1_5":     gap_1_5,
        "bm25_std":         float(scores.std()),
        "bm25_range":       score_range,
        "bm25_cv":          score_cv,
        "bm25_entropy":     entropy,
        "bm25_mass_top1":   float(prob[0]),
        "bm25_mass_top3":   float(prob[:3].sum()) if n >= 3 else float(prob.sum()),
        "bm25_mass_top5":   float(prob[:5].sum()) if n >= 5 else float(prob.sum()),
        # overlap
        "overlap_top1":     ov1,
        "overlap_top3":     ov3,
        "overlap_top5":     ov5,
        "overlap_top10":    ov10,
        # context
        "num_docs":         float(n),
        "top1_title_in_q":  top1_title_in_q,
    }


def _feature_keys() -> list[str]:
    return list(extract_bm25_features("dummy question?", [{"title": "t", "text": "x"}]).keys())


def extract_all_features(question: str, docs: list[dict]) -> dict[str, float]:
    """BM25 features (27) + sentence embedding (384) = 411 features total."""
    feats = extract_bm25_features(question, docs)
    enc = _get_sentence_encoder()
    emb = enc.encode(question, show_progress_bar=False)
    for i, v in enumerate(emb):
        feats[f"emb_{i}"] = float(v)
    return feats


def batch_extract_all_features(questions: list[str], docs_list: list[list[dict]]) -> list[dict[str, float]]:
    """Vectorised version: encodes all questions in one batch (faster)."""
    bm25_feats = [extract_bm25_features(q, d) for q, d in zip(questions, docs_list)]
    enc = _get_sentence_encoder()
    embeddings = enc.encode(questions, batch_size=256, show_progress_bar=False)
    combined = []
    for feats, emb in zip(bm25_feats, embeddings):
        f = dict(feats)
        for i, v in enumerate(emb):
            f[f"emb_{i}"] = float(v)
        combined.append(f)
    return combined
