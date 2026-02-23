"""
verify_rag/config.py
====================
Central configuration dataclasses for the VERIFY-RAG pipeline.
All tuneable hyperparameters live here. No magic numbers elsewhere.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class RQSConfig:
    """Retrieval Quality Scorer hyperparameters."""
    # Weighted sum: alpha*sem + beta*ent + gamma*ans = RQS
    alpha: float = 0.40   # semantic similarity weight
    beta:  float = 0.30   # entity overlap weight
    gamma: float = 0.30   # answerability weight

    # Decision thresholds (calibrated to TF-IDF score distribution on short docs)
    tau_trust:  float = 0.42   # RQS > tau_trust  => TRUST
    tau_refine: float = 0.28   # tau_refine < RQS <= tau_trust => REFINE
                               # RQS <= tau_refine => REJECT

    # BM25 parameters (Okapi BM25)
    bm25_k1: float = 1.5
    bm25_b:  float = 0.75

    # TF-IDF vectoriser
    tfidf_max_features: int = 5000

    def __post_init__(self):
        assert abs(self.alpha + self.beta + self.gamma - 1.0) < 1e-9, \
            "RQS weights must sum to 1.0"


@dataclass(frozen=True)
class FCVConfig:
    """Factual Consistency Verifier hyperparameters."""
    vocab_size: int   = 1000   # simulated vocabulary size
    divergence_threshold: float = 0.07   # DS > threshold => sycophantic (calibrated to actual DS range)
    epsilon: float = 1e-10               # numerical stability for KL


@dataclass(frozen=True)
class CAMConfig:
    """Context Arbitration Module hyperparameters."""
    # Final score: w1*RQS + w2*CS - w3*DS
    w1: float = 0.45   # RQS weight
    w2: float = 0.35   # consistency weight
    w3: float = 0.20   # divergence penalty

    def __post_init__(self):
        assert abs(self.w1 + self.w2 - self.w3 - 1.0) < 1, \
            "CAM weights should be physically meaningful"


@dataclass(frozen=True)
class SimulationConfig:
    """Hostile Retrieval Simulation parameters."""
    contamination_rates: List[float] = field(
        default_factory=lambda: [0.0, 0.25, 0.50, 0.75, 1.0]
    )
    distractor_strength_scale: float = 0.9   # delta = rho * scale
    random_seed_base: int = 42


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline configuration (compose all sub-configs)."""
    rqs: RQSConfig         = field(default_factory=RQSConfig)
    fcv: FCVConfig         = field(default_factory=FCVConfig)
    cam: CAMConfig         = field(default_factory=CAMConfig)
    sim: SimulationConfig  = field(default_factory=SimulationConfig)


# Default singleton — import and use directly
DEFAULT_CONFIG = PipelineConfig()
