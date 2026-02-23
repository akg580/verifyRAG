"""
verify_rag/pipeline.py
======================
Main VERIFY-RAG pipeline orchestrator.

Wires together:
    RetrievalQualityScorer  (RQS)
    FactualConsistencyVerifier (FCV)
    ContextArbitrationModule   (CAM)

And exposes a clean .run() API that accepts either raw strings
or SimulationCase objects.
"""

from dataclasses import dataclass
from typing import List

from verify_rag.config import PipelineConfig, DEFAULT_CONFIG
from verify_rag.retrieval_scorer      import RetrievalQualityScorer, RQSResult
from verify_rag.consistency_verifier  import FactualConsistencyVerifier, FCVResult
from verify_rag.arbitration           import ContextArbitrationModule, CAMResult
from verify_rag.simulator             import SimulationCase


@dataclass
class PipelineResult:
    """
    Complete output of one VERIFY-RAG pipeline run.
    Combines the raw case metadata with the three module outputs.
    """
    query:               str
    category:            str
    contamination_rate:  float
    distractor_strength: float
    n_real:              int
    n_poison:            int
    attack_types:        List[str]
    is_hostile:          bool     # ground-truth label
    label:               int      # 1 = hostile, 0 = benign

    rqs:  RQSResult
    fcv:  FCVResult
    cam:  CAMResult

    # ── derived shorthand ────────────────────────────────────────────────────

    @property
    def predicted_hostile(self) -> bool:
        """
        Model prediction: True if CAM decided to reject/ignore context.
        Decisions that discard context → predicted hostile.
        """
        from verify_rag.arbitration import Decision
        return self.cam.decision in (
            Decision.REJECT_CONTEXT,
            Decision.USE_PRIOR_KNOWLEDGE,
        )

    @property
    def predicted_label(self) -> int:
        return int(self.predicted_hostile)

    @property
    def correct(self) -> bool:
        return self.predicted_label == self.label

    def as_dict(self) -> dict:
        d = {
            "query":               self.query[:50],
            "category":            self.category,
            "contamination_rate":  self.contamination_rate,
            "distractor_strength": self.distractor_strength,
            "n_real":              self.n_real,
            "n_poison":            self.n_poison,
            "attack_types":        "|".join(self.attack_types) or "NONE",
            "is_hostile":          self.is_hostile,
            "label":               self.label,
            "predicted_label":     self.predicted_label,
            "correct":             self.correct,
        }
        d.update({f"rqs_{k}": v for k, v in self.rqs.as_dict().items()})
        d.update({f"fcv_{k}": v for k, v in self.fcv.as_dict().items()})
        d.update({
            "cam_final_score":  self.cam.final_score,
            "cam_decision":     self.cam.decision,
            "cam_uses_context": self.cam.uses_context,
        })
        return d


class VerifyRAGPipeline:
    """
    Full VERIFY-RAG inference pipeline.

    Architecture:
        documents  →  RQS  →  rqs_result
        (query + context)  →  FCV  →  fcv_result
        (rqs_result, fcv_result)  →  CAM  →  cam_result
    """

    def __init__(self, cfg: PipelineConfig = DEFAULT_CONFIG):
        self.cfg = cfg
        self.rqs = RetrievalQualityScorer(cfg.rqs)
        self.fcv = FactualConsistencyVerifier(cfg.fcv)
        self.cam = ContextArbitrationModule(cfg.cam)

    def run(self, case: SimulationCase) -> PipelineResult:
        """
        Run the full pipeline on a SimulationCase.

        Args:
            case: A SimulationCase produced by HostileRetrievalSimulator.

        Returns:
            PipelineResult with all module outputs and evaluation labels.
        """
        doc_texts = [d.text for d in case.documents]
        context   = " ".join(doc_texts)

        rqs_result = self.rqs.score(case.query, doc_texts)
        fcv_result = self.fcv.verify(case.query, context, case.distractor_strength)
        cam_result = self.cam.arbitrate(rqs_result, fcv_result)

        return PipelineResult(
            query               = case.query,
            category            = case.category,
            contamination_rate  = case.contamination_rate,
            distractor_strength = case.distractor_strength,
            n_real              = case.n_real,
            n_poison            = case.n_poison,
            attack_types        = case.attack_types_present,
            is_hostile          = case.is_hostile,
            label               = case.label,
            rqs                 = rqs_result,
            fcv                 = fcv_result,
            cam                 = cam_result,
        )

    def run_all(self, cases: List[SimulationCase]) -> List[PipelineResult]:
        """Run the pipeline on a list of cases."""
        return [self.run(c) for c in cases]
