"""
verify_rag/arbitration.py
=========================
Context Arbitration Module (CAM) — Module 3 of VERIFY-RAG.

Fuses RQS and FCV results into a single decision using a deterministic
decision matrix, and computes the Final Score (FS).

    FS(q, D) = w1 · RQS  +  w2 · CS  -  w3 · DS

Decision matrix:
┌──────────────┬──────────────┬──────────────────────┐
│ RQS Verdict  │ Sycophantic? │ Decision             │
├──────────────┼──────────────┼──────────────────────┤
│ TRUST        │ False        │ USE_CONTEXT          │
│ TRUST        │ True         │ VERIFY_THEN_USE      │
│ REFINE       │ False        │ REFINE_CONTEXT       │
│ REFINE       │ True         │ USE_PRIOR_KNOWLEDGE  │
│ REJECT       │ Any          │ REJECT_CONTEXT       │
└──────────────┴──────────────┴──────────────────────┘
"""

from dataclasses import dataclass
from typing import Tuple

from verify_rag.config import CAMConfig
from verify_rag.retrieval_scorer import RQSResult
from verify_rag.consistency_verifier import FCVResult


# ──────────────────────────────────────────────────────────────────────────────
# Decision enum + metadata
# ──────────────────────────────────────────────────────────────────────────────

class Decision:
    USE_CONTEXT          = "USE_CONTEXT"
    VERIFY_THEN_USE      = "VERIFY_THEN_USE"
    REFINE_CONTEXT       = "REFINE_CONTEXT"
    USE_PRIOR_KNOWLEDGE  = "USE_PRIOR_KNOWLEDGE"
    REJECT_CONTEXT       = "REJECT_CONTEXT"

    DESCRIPTIONS = {
        USE_CONTEXT:
            "Context is reliable. Proceed with answer generation from retrieved docs.",
        VERIFY_THEN_USE:
            "Context retrieved but belief-drift detected. Cross-validate before use.",
        REFINE_CONTEXT:
            "Context partially relevant. Apply re-ranking / passage filtering.",
        USE_PRIOR_KNOWLEDGE:
            "Context is misleading. Discard and answer from model's internal knowledge.",
        REJECT_CONTEXT:
            "Context is irrelevant or adversarial. Hard-discard; answer from prior only.",
    }

    # Whether this decision results in context being used at all
    USES_CONTEXT = {
        USE_CONTEXT:         True,
        VERIFY_THEN_USE:     True,   # conditionally
        REFINE_CONTEXT:      True,   # after filtering
        USE_PRIOR_KNOWLEDGE: False,
        REJECT_CONTEXT:      False,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CAMResult:
    """Full output of the Context Arbitration Module."""
    final_score:  float    # FS = w1·RQS + w2·CS - w3·DS
    decision:     str      # one of Decision.*
    description:  str      # human-readable explanation
    uses_context: bool     # True if decision keeps context in the pipeline

    rqs_result:   RQSResult
    fcv_result:   FCVResult

    def as_dict(self) -> dict:
        d = {
            "final_score":  self.final_score,
            "decision":     self.decision,
            "uses_context": self.uses_context,
        }
        d.update({f"rqs_{k}": v for k, v in self.rqs_result.as_dict().items()})
        d.update({f"fcv_{k}": v for k, v in self.fcv_result.as_dict().items()})
        return d


# ──────────────────────────────────────────────────────────────────────────────
# ContextArbitrationModule
# ──────────────────────────────────────────────────────────────────────────────

class ContextArbitrationModule:
    """
    Fuses RQS and FCV outputs into a final arbitration decision.

    Usage:
        cam = ContextArbitrationModule()
        result = cam.arbitrate(rqs_result, fcv_result)
    """

    def __init__(self, cfg: CAMConfig = CAMConfig()):
        self.cfg = cfg

    def _final_score(self, rqs: float, cs: float, ds: float) -> float:
        """
        Compute the Final Score (FS).

            FS = w1 · RQS  +  w2 · CS  -  w3 · DS

        Higher FS → context is both relevant AND consistent with the model's prior.
        """
        return round(
            self.cfg.w1 * rqs + self.cfg.w2 * cs - self.cfg.w3 * ds,
            4
        )

    def _decision(self, rqs_verdict: str, is_sycophantic: bool) -> str:
        """Apply the 5-cell decision matrix."""
        if rqs_verdict == "REJECT":
            return Decision.REJECT_CONTEXT
        if rqs_verdict == "TRUST":
            return Decision.USE_CONTEXT if not is_sycophantic else Decision.VERIFY_THEN_USE
        # REFINE
        return Decision.REFINE_CONTEXT if not is_sycophantic else Decision.USE_PRIOR_KNOWLEDGE

    def arbitrate(self, rqs_result: RQSResult, fcv_result: FCVResult) -> CAMResult:
        """
        Produce the final arbitration result.

        Args:
            rqs_result: Output of RetrievalQualityScorer.score()
            fcv_result: Output of FactualConsistencyVerifier.verify()

        Returns:
            CAMResult with final score, decision, and full diagnostic data.
        """
        fs       = self._final_score(rqs_result.rqs,
                                     fcv_result.consistency_score,
                                     fcv_result.divergence_score)
        decision = self._decision(rqs_result.verdict, fcv_result.is_sycophantic)

        return CAMResult(
            final_score  = fs,
            decision     = decision,
            description  = Decision.DESCRIPTIONS[decision],
            uses_context = Decision.USES_CONTEXT[decision],
            rqs_result   = rqs_result,
            fcv_result   = fcv_result,
        )
