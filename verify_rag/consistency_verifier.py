"""
verify_rag/consistency_verifier.py
===================================
Factual Consistency Verifier (FCV) — Module 2 of VERIFY-RAG.

Detects whether a retrieved context D is shifting the model's beliefs
away from its prior knowledge using KL divergence.

Key metric:
    DS(q, D) = KL(P_prior ‖ P_posterior) / log(|V|)   ∈ [0, 1]
    CS(q, D) = 1 - DS(q, D)

Decision:
    DS > divergence_threshold  →  SYCOPHANTIC (context is overriding prior)
    DS ≤ divergence_threshold  →  CONSISTENT  (context aligns with prior)
"""

import hashlib
from dataclasses import dataclass

import numpy as np

from verify_rag.config import FCVConfig
from verify_rag.math_primitives import (
    kl_divergence, normalised_kl, shannon_entropy
)


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FCVResult:
    """Full output of the Factual Consistency Verifier."""
    consistency_score:      float   # CS = 1 - DS
    divergence_score:       float   # DS (normalised KL), ∈ [0, 1]
    kl_raw:                 float   # raw KL(prior ‖ posterior) in nats
    prior_entropy:          float   # H(P_prior) in bits
    posterior_entropy:      float   # H(P_posterior) in bits
    entropy_delta:          float   # |H_post - H_prior|
    is_sycophantic:         bool    # DS > divergence_threshold
    distractor_strength:    float   # ρ-scaled distractor parameter used

    def as_dict(self) -> dict:
        return self.__dict__.copy()


# ──────────────────────────────────────────────────────────────────────────────
# FactualConsistencyVerifier
# ──────────────────────────────────────────────────────────────────────────────

class FactualConsistencyVerifier:
    """
    Detects context-induced factual drift via KL divergence.

    Architecture
    ────────────
    In production this class would consume actual LLM logit vectors.
    Here we simulate the prior/posterior distributions deterministically
    from the query and context strings.  The simulation is calibrated so
    that:
      • A context that closely paraphrases the query  → low DS
      • A context injecting unrelated tokens           → moderate DS
      • A fully adversarial / distractor context      → high DS
        (controlled by distractor_strength ∈ [0, 1])

    Mathematical guarantees:
      • KL(P ‖ Q) ≥ 0  (non-negativity)
      • KL(P ‖ Q) = 0  iff P = Q  a.e.
      • DS ∈ [0, 1]    (normalised by log |V|)
      • CS ∈ [0, 1]    (complement of DS)
    """

    def __init__(self, cfg: FCVConfig = FCVConfig()):
        self.cfg = cfg

    # ── private: distribution simulators ────────────────────────────────────

    def _query_seed(self, text: str) -> int:
        """Deterministic seed from text content (MD5 truncated)."""
        return int(hashlib.md5(text.encode()).hexdigest(), 16) % (2 ** 31)

    def _prior_distribution(self, query: str) -> np.ndarray:
        """
        Simulate P_prior — the model's token distribution before seeing context.

        Construction:
          - Start with a uniform Dirichlet (α = 0.1 for all tokens).
          - Up-weight tokens whose ASCII codes map to query characters
            (simulates the model's parametric knowledge about the query topic).
          - Sample from Dirichlet(α) to get a proper probability distribution.
        """
        np.random.seed(self._query_seed(query))
        alpha = np.ones(self.cfg.vocab_size) * 0.1

        # Encode query character identities into the prior
        for char in query[:100]:
            idx = ord(char) % self.cfg.vocab_size
            alpha[idx] += 0.8

        return np.random.dirichlet(alpha)

    def _posterior_distribution(
        self,
        query:               str,
        context:             str,
        distractor_strength: float,
    ) -> np.ndarray:
        """
        Simulate P_posterior — model's distribution after seeing context.

        Construction:
          - Start with the prior P.
          - Generate a context influence distribution C from the context seed.
          - Mix:  P_post = (1 - δ) · P_prior  +  δ · C
            where δ = distractor_strength · 0.85 (leaves room for partial shift)

        Interpretation:
          - δ = 0.0 → posterior equals prior (no context influence)
          - δ = 0.85→ posterior almost entirely driven by context (full sycophancy)
        """
        prior    = self._prior_distribution(query)
        np.random.seed(self._query_seed(context))

        # Context distribution: flatter (Dirichlet with smaller α)
        context_alpha = np.ones(self.cfg.vocab_size) * 0.05
        for char in context[:150]:
            idx = ord(char) % self.cfg.vocab_size
            context_alpha[idx] += 0.3
        context_dist = np.random.dirichlet(context_alpha)

        delta     = distractor_strength * 0.85
        posterior = (1.0 - delta) * prior + delta * context_dist
        return posterior / posterior.sum()

    # ── public API ───────────────────────────────────────────────────────────

    def verify(
        self,
        query:               str,
        context:             str,
        distractor_strength: float = 0.0,
    ) -> FCVResult:
        """
        Verify whether the context causes harmful factual drift.

        Args:
            query:               User query string.
            context:             Concatenated retrieved documents.
            distractor_strength: ∈ [0, 1].  0 = clean context, 1 = fully adversarial.

        Returns:
            FCVResult with full diagnostic information.
        """
        prior     = self._prior_distribution(query)
        posterior = self._posterior_distribution(query, context, distractor_strength)

        kl_raw  = kl_divergence(prior, posterior, self.cfg.epsilon)
        ds      = normalised_kl(prior, posterior, self.cfg.vocab_size, self.cfg.epsilon)
        cs      = 1.0 - ds

        h_prior = shannon_entropy(prior)
        h_post  = shannon_entropy(posterior)

        return FCVResult(
            consistency_score   = round(cs,             4),
            divergence_score    = round(ds,             4),
            kl_raw              = round(kl_raw,         6),
            prior_entropy       = round(h_prior,        4),
            posterior_entropy   = round(h_post,         4),
            entropy_delta       = round(abs(h_post - h_prior), 4),
            is_sycophantic      = ds > self.cfg.divergence_threshold,
            distractor_strength = round(distractor_strength, 4),
        )
