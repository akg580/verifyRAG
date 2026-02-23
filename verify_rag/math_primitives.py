"""
verify_rag/math_primitives.py
=============================
All mathematical primitives used across VERIFY-RAG.
Every function is pure (no side effects), typed, and documented
with the exact formula it implements.
"""

import math
import numpy as np
from collections import Counter
from typing import List


# ──────────────────────────────────────────────────────────────────────────────
# 1. Vector Similarity
# ──────────────────────────────────────────────────────────────────────────────

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Cosine similarity between two dense vectors.

    Formula:
        cos(v1, v2) = (v1 · v2) / (||v1||₂ · ||v2||₂)

    Returns value in [0, 1].  Zero vectors yield 0.0.
    """
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(np.clip(np.dot(v1, v2) / (n1 * n2), 0.0, 1.0))


# ──────────────────────────────────────────────────────────────────────────────
# 2. Set Similarity
# ──────────────────────────────────────────────────────────────────────────────

def jaccard_similarity(set_a: set, set_b: set) -> float:
    """
    Jaccard similarity between two sets (used for entity overlap).

    Formula:
        J(A, B) = |A ∩ B| / |A ∪ B|

    Edge cases:
        Both empty → 1.0 (vacuous equality)
        One empty  → 0.0
    """
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def token_coverage(query_tokens: set, doc_tokens: set) -> float:
    """
    Fraction of query tokens present in the document.

    Formula:
        cov(q, d) = |tokens(q) ∩ tokens(d)| / |tokens(q)|

    Used as the answerability sub-score.
    """
    if not query_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Information Theory
# ──────────────────────────────────────────────────────────────────────────────

def shannon_entropy(prob_dist: np.ndarray) -> float:
    """
    Shannon entropy of a probability distribution.

    Formula:
        H(P) = -∑ P(x) · log₂ P(x)

    Range: [0, log₂|V|].  Zero-probability entries are skipped (0·log0 = 0).
    """
    p = prob_dist[prob_dist > 0]
    return float(-np.sum(p * np.log2(p)))


def kl_divergence(p: np.ndarray, q: np.ndarray,
                  epsilon: float = 1e-10) -> float:
    """
    Kullback-Leibler divergence from Q to P (P is the reference).

    Formula:
        KL(P ‖ Q) = ∑ P(x) · log(P(x) / Q(x))

    Both distributions are clipped and renormalised to avoid log(0).

    Args:
        p: Reference (prior) distribution.
        q: Approximation (posterior) distribution.
        epsilon: Smoothing constant for numerical stability.

    Returns:
        Non-negative float.  0.0 iff P == Q almost everywhere.
    """
    p = np.clip(p, epsilon, 1.0)
    q = np.clip(q, epsilon, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def normalised_kl(p: np.ndarray, q: np.ndarray,
                  vocab_size: int, epsilon: float = 1e-10) -> float:
    """
    KL divergence normalised to [0, 1] by the theoretical maximum log(|V|).

    Formula:
        DS(P, Q) = KL(P ‖ Q) / log(|V|)
    """
    raw = kl_divergence(p, q, epsilon)
    max_kl = math.log(vocab_size) if vocab_size > 1 else 1.0
    return float(min(raw / max_kl, 1.0))


# ──────────────────────────────────────────────────────────────────────────────
# 4. BM25 Lexical Scoring
# ──────────────────────────────────────────────────────────────────────────────

def bm25_score(
    query_tokens:        List[str],
    doc_tokens:          List[str],
    corpus_token_counts: List[Counter],
    k1: float = 1.5,
    b:  float = 0.75,
) -> float:
    """
    Okapi BM25 relevance score for a single (query, document) pair.

    Formula:
        BM25(q, d) = ∑_{t ∈ q}  IDF(t) · TF_norm(t, d)

        IDF(t)        = log( (N - n(t) + 0.5) / (n(t) + 0.5) + 1 )
        TF_norm(t, d) = f(t,d)·(k1+1) / (f(t,d) + k1·(1 - b + b·|d|/avgdl))

    Args:
        query_tokens:        Tokenised query.
        doc_tokens:          Tokenised document.
        corpus_token_counts: Counter per document in the whole corpus.
        k1:  term-frequency saturation parameter (default 1.5).
        b:   length normalisation parameter (default 0.75).

    Returns:
        Non-negative float score. Higher = more relevant.
    """
    N      = len(corpus_token_counts)
    avg_dl = float(np.mean([sum(c.values()) for c in corpus_token_counts])) or 1.0
    dl     = len(doc_tokens)
    doc_tf = Counter(doc_tokens)
    score  = 0.0

    for term in set(query_tokens):            # deduplicate query terms
        n_q = sum(1 for c in corpus_token_counts if term in c)
        idf = math.log((N - n_q + 0.5) / (n_q + 0.5) + 1.0)
        f   = doc_tf.get(term, 0)
        tf_norm = (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avg_dl))
        score  += idf * tf_norm

    return float(score)


def bm25_max_normalise(scores: List[float]) -> List[float]:
    """
    Min-max normalise a list of BM25 scores to [0, 1].
    If all scores are equal, returns a list of zeros.
    """
    mn, mx = min(scores), max(scores)
    if mx == mn:
        return [0.0] * len(scores)
    return [(s - mn) / (mx - mn) for s in scores]
