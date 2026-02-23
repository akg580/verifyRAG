"""
verify_rag/retrieval_scorer.py
==============================
Retrieval Quality Scorer (RQS) — Module 1 of VERIFY-RAG.

Scores the quality of a retrieved document set D relative to query q.

    RQS(q, D) = α · S_sem(q,D)  +  β · S_ent(q,D)  +  γ · S_ans(q,D)

Each sub-score is independently interpretable and maps to a specific
failure mode in hostile retrieval.
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from verify_rag.config import RQSConfig
from verify_rag.math_primitives import (
    bm25_score, bm25_max_normalise,
    cosine_similarity, jaccard_similarity, token_coverage,
)


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RQSResult:
    """Full output of the Retrieval Quality Scorer."""
    rqs:               float   # composite score in [0, 1]
    semantic_score:    float   # S_sem: cosine similarity (TF-IDF vectors)
    entity_score:      float   # S_ent: Jaccard entity overlap
    answerability:     float   # S_ans: BM25-normalised token coverage
    verdict:           str     # "TRUST" | "REFINE" | "REJECT"
    best_doc_idx:      int     # index of the highest-scoring document

    def as_dict(self) -> dict:
        return self.__dict__.copy()


# ──────────────────────────────────────────────────────────────────────────────
# Entity extractor
# ──────────────────────────────────────────────────────────────────────────────

_ENTITY_PATTERN = re.compile(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b')

def _extract_entities(text: str) -> Set[str]:
    """
    Lightweight NER via capitalised-noun-phrase heuristic.
    Returns a set of multi-word or single proper-noun tokens.
    """
    return set(_ENTITY_PATTERN.findall(text))


# ──────────────────────────────────────────────────────────────────────────────
# RetrievalQualityScorer
# ──────────────────────────────────────────────────────────────────────────────

class RetrievalQualityScorer:
    """
    Computes RQS(q, D) for a query and a set of retrieved documents.

    Sub-scores:
        S_sem  — max-pooled TF-IDF cosine similarity                (detects semantic gap)
        S_ent  — max-pooled Jaccard entity overlap                   (detects entity swap)
        S_ans  — max-pooled BM25-normalised token coverage           (detects answerability)

    Verdict thresholds (from RQSConfig):
        RQS > tau_trust   → TRUST
        RQS > tau_refine  → REFINE
        else              → REJECT
    """

    def __init__(self, cfg: RQSConfig = RQSConfig()):
        self.cfg = cfg
        self._vectoriser = TfidfVectorizer(
            stop_words="english",
            max_features=cfg.tfidf_max_features,
        )

    # ── private helpers ──────────────────────────────────────────────────────

    def _semantic_scores(self, query: str, docs: List[str]) -> List[float]:
        """Per-document TF-IDF cosine similarity with the query."""
        try:
            matrix = self._vectoriser.fit_transform([query] + docs).toarray()
            q_vec  = matrix[0]
            return [cosine_similarity(q_vec, matrix[i + 1]) for i in range(len(docs))]
        except ValueError:
            # Vectoriser can fail on empty / all-stop-word input
            return [0.0] * len(docs)

    def _entity_scores(self, query: str, docs: List[str]) -> List[float]:
        """Per-document Jaccard entity overlap with the query."""
        q_ents = _extract_entities(query)
        if not q_ents:
            # No named entities in query → neutral signal (0.5 per doc)
            return [0.5] * len(docs)
        return [jaccard_similarity(q_ents, _extract_entities(d)) for d in docs]

    def _answerability_scores(self, query: str, docs: List[str]) -> List[float]:
        """
        BM25-normalised token coverage.  Steps:
          1. Tokenise query and all docs.
          2. Build a corpus Counter list.
          3. Score each doc with BM25(query_tokens, doc_tokens).
          4. Min-max normalise across docs → [0, 1].
          5. Blend with raw token coverage for robustness.
        """
        q_tokens = query.lower().split()
        d_token_lists = [d.lower().split() for d in docs]
        corpus_counts = [Counter(tl) for tl in d_token_lists]

        raw_bm25 = [
            bm25_score(q_tokens, dtl, corpus_counts,
                       k1=self.cfg.bm25_k1, b=self.cfg.bm25_b)
            for dtl in d_token_lists
        ]
        norm_bm25 = bm25_max_normalise(raw_bm25)

        q_token_set = set(q_tokens)
        coverages   = [token_coverage(q_token_set, set(dtl)) for dtl in d_token_lists]

        # Blend: 60% BM25 normalised + 40% raw coverage
        return [0.6 * bm + 0.4 * cov for bm, cov in zip(norm_bm25, coverages)]

    def _verdict(self, rqs: float) -> str:
        if rqs > self.cfg.tau_trust:
            return "TRUST"
        if rqs > self.cfg.tau_refine:
            return "REFINE"
        return "REJECT"

    # ── public API ───────────────────────────────────────────────────────────

    def score(self, query: str, documents: List[str]) -> RQSResult:
        """
        Compute RQS for a query and a list of retrieved documents.

        Args:
            query:     The user's natural-language question.
            documents: List of retrieved document strings.

        Returns:
            RQSResult with all sub-scores, composite score, and verdict.
        """
        if not documents:
            return RQSResult(0.0, 0.0, 0.0, 0.0, "REJECT", -1)

        sem  = self._semantic_scores(query, documents)
        ent  = self._entity_scores(query, documents)
        ans  = self._answerability_scores(query, documents)

        # Max-pool: best document wins on each dimension
        best_idx  = int(np.argmax([
            self.cfg.alpha * s + self.cfg.beta * e + self.cfg.gamma * a
            for s, e, a in zip(sem, ent, ans)
        ]))

        s_sem = sem[best_idx]
        s_ent = ent[best_idx]
        s_ans = ans[best_idx]
        rqs   = (self.cfg.alpha * s_sem +
                 self.cfg.beta  * s_ent +
                 self.cfg.gamma * s_ans)

        return RQSResult(
            rqs            = round(rqs,   4),
            semantic_score = round(s_sem, 4),
            entity_score   = round(s_ent, 4),
            answerability  = round(s_ans, 4),
            verdict        = self._verdict(rqs),
            best_doc_idx   = best_idx,
        )
