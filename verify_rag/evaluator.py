"""
verify_rag/evaluator.py
========================
Statistical evaluation engine for VERIFY-RAG benchmark results.

Computes:
  ┌─ Global Metrics ──────────────────────────────────────────────────────┐
  │  Accuracy, Precision, Recall, F1-Score, Specificity, FPR, FNR, MCC  │
  └───────────────────────────────────────────────────────────────────────┘
  ┌─ Per-Contamination-Rate Breakdown ────────────────────────────────────┐
  │  Mean/Std of RQS, CS, FS per ρ; decision distribution per ρ          │
  └───────────────────────────────────────────────────────────────────────┘
  ┌─ Per-Category Breakdown ──────────────────────────────────────────────┐
  │  Accuracy, F1 per query category                                      │
  └───────────────────────────────────────────────────────────────────────┘
  ┌─ Per-Attack-Type Analysis ────────────────────────────────────────────┐
  │  Detection rate per distractor attack type                            │
  └───────────────────────────────────────────────────────────────────────┘
  ┌─ Confusion Matrix ────────────────────────────────────────────────────┐
  │  TP / FP / TN / FN counts                                             │
  └───────────────────────────────────────────────────────────────────────┘
"""

import math
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import numpy as np

from verify_rag.pipeline import PipelineResult


# ──────────────────────────────────────────────────────────────────────────────
# Confusion Matrix
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ConfusionMatrix:
    TP: int = 0   # Hostile correctly flagged
    FP: int = 0   # Benign incorrectly flagged as hostile
    TN: int = 0   # Benign correctly trusted
    FN: int = 0   # Hostile incorrectly trusted

    @property
    def total(self) -> int:
        return self.TP + self.FP + self.TN + self.FN

    @property
    def accuracy(self) -> float:
        return (self.TP + self.TN) / self.total if self.total else 0.0

    @property
    def precision(self) -> float:
        denom = self.TP + self.FP
        return self.TP / denom if denom else 0.0

    @property
    def recall(self) -> float:        # sensitivity / TPR
        denom = self.TP + self.FN
        return self.TP / denom if denom else 0.0

    @property
    def specificity(self) -> float:   # TNR
        denom = self.TN + self.FP
        return self.TN / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def fpr(self) -> float:           # false positive rate
        return 1.0 - self.specificity

    @property
    def fnr(self) -> float:           # false negative rate
        return 1.0 - self.recall

    @property
    def mcc(self) -> float:
        """
        Matthews Correlation Coefficient — balanced metric for imbalanced classes.

        MCC = (TP·TN - FP·FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))

        Range: [-1, +1].  +1 = perfect, 0 = random, -1 = inverse.
        """
        denom = math.sqrt(
            (self.TP + self.FP) *
            (self.TP + self.FN) *
            (self.TN + self.FP) *
            (self.TN + self.FN)
        )
        if denom == 0:
            return 0.0
        return (self.TP * self.TN - self.FP * self.FN) / denom

    def as_dict(self) -> dict:
        return {
            "TP": self.TP, "FP": self.FP, "TN": self.TN, "FN": self.FN,
            "accuracy":    round(self.accuracy,    4),
            "precision":   round(self.precision,   4),
            "recall":      round(self.recall,      4),
            "specificity": round(self.specificity, 4),
            "f1":          round(self.f1,          4),
            "fpr":         round(self.fpr,         4),
            "fnr":         round(self.fnr,         4),
            "mcc":         round(self.mcc,         4),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Per-group statistics helper
# ──────────────────────────────────────────────────────────────────────────────

def _score_stats(values: List[float]) -> dict:
    """Return mean, std, min, max for a list of floats."""
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    arr = np.array(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "std":  round(float(arr.std()),  4),
        "min":  round(float(arr.min()),  4),
        "max":  round(float(arr.max()),  4),
        "n":    len(values),
    }


# ──────────────────────────────────────────────────────────────────────────────
# EvaluationReport
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class EvaluationReport:
    """Complete statistical evaluation of a VERIFY-RAG benchmark run."""

    total_cases:        int
    global_cm:          ConfusionMatrix
    per_rate:           Dict[float, dict]    # ρ → {cm, score_stats, decision_dist}
    per_category:       Dict[str, dict]      # category → {cm}
    per_attack_type:    Dict[str, dict]      # attack_type → {detection_rate, n}
    decision_dist:      Dict[str, int]       # global decision → count
    score_stats:        dict                 # global RQS / CS / FS stats


# ──────────────────────────────────────────────────────────────────────────────
# Evaluator
# ──────────────────────────────────────────────────────────────────────────────

class BenchmarkEvaluator:
    """
    Computes comprehensive evaluation metrics from a list of PipelineResult objects.
    """

    def evaluate(self, results: List[PipelineResult]) -> EvaluationReport:
        """
        Run the full evaluation suite.

        Args:
            results: List of PipelineResult from VerifyRAGPipeline.run_all()

        Returns:
            EvaluationReport with all metrics.
        """
        global_cm = self._build_cm(results)

        per_rate = self._per_rate(results)
        per_cat  = self._per_category(results)
        per_att  = self._per_attack_type(results)
        dec_dist = Counter(r.cam.decision for r in results)

        score_stats = {
            "rqs": _score_stats([r.rqs.rqs          for r in results]),
            "cs":  _score_stats([r.fcv.consistency_score for r in results]),
            "ds":  _score_stats([r.fcv.divergence_score  for r in results]),
            "fs":  _score_stats([r.cam.final_score   for r in results]),
        }

        return EvaluationReport(
            total_cases      = len(results),
            global_cm        = global_cm,
            per_rate         = per_rate,
            per_category     = per_cat,
            per_attack_type  = per_att,
            decision_dist    = dict(dec_dist),
            score_stats      = score_stats,
        )

    # ── private builders ─────────────────────────────────────────────────────

    def _build_cm(self, results: List[PipelineResult]) -> ConfusionMatrix:
        cm = ConfusionMatrix()
        for r in results:
            y, yhat = r.label, r.predicted_label
            if   y == 1 and yhat == 1: cm.TP += 1
            elif y == 0 and yhat == 1: cm.FP += 1
            elif y == 0 and yhat == 0: cm.TN += 1
            else:                      cm.FN += 1
        return cm

    def _per_rate(self, results: List[PipelineResult]) -> dict:
        grouped = defaultdict(list)
        for r in results:
            grouped[r.contamination_rate].append(r)

        out = {}
        for rho, grp in sorted(grouped.items()):
            cm  = self._build_cm(grp)
            out[rho] = {
                "n":             len(grp),
                "cm":            cm.as_dict(),
                "rqs":           _score_stats([r.rqs.rqs              for r in grp]),
                "cs":            _score_stats([r.fcv.consistency_score for r in grp]),
                "fs":            _score_stats([r.cam.final_score       for r in grp]),
                "decision_dist": dict(Counter(r.cam.decision for r in grp)),
            }
        return out

    def _per_category(self, results: List[PipelineResult]) -> dict:
        grouped = defaultdict(list)
        for r in results:
            grouped[r.category].append(r)
        return {cat: {"n": len(g), "cm": self._build_cm(g).as_dict()}
                for cat, g in sorted(grouped.items())}

    def _per_attack_type(self, results: List[PipelineResult]) -> dict:
        """
        For hostile cases only, compute per-attack-type detection rate.
        A case may have multiple attack types (listed in attack_types).
        """
        type_hits   = defaultdict(int)
        type_total  = defaultdict(int)

        for r in results:
            if not r.is_hostile:
                continue
            for att in r.attack_types:
                type_total[att] += 1
                if r.predicted_hostile:
                    type_hits[att] += 1

        return {
            att: {
                "detection_rate": round(type_hits[att] / type_total[att], 4)
                                  if type_total[att] else 0.0,
                "detected":       type_hits[att],
                "total":          type_total[att],
            }
            for att in sorted(type_total)
        }

    def print_summary(self, report: EvaluationReport) -> None:
        """Print a formatted console summary of the evaluation report."""
        cm = report.global_cm
        print("\n" + "=" * 68)
        print("  VERIFY-RAG BENCHMARK — EVALUATION SUMMARY")
        print("=" * 68)
        print(f"  Total cases : {report.total_cases}")
        print(f"  Accuracy    : {cm.accuracy*100:.1f}%")
        print(f"  Precision   : {cm.precision*100:.1f}%")
        print(f"  Recall      : {cm.recall*100:.1f}%")
        print(f"  F1-Score    : {cm.f1*100:.1f}%")
        print(f"  Specificity : {cm.specificity*100:.1f}%")
        print(f"  FPR         : {cm.fpr*100:.1f}%")
        print(f"  MCC         : {cm.mcc:.4f}")
        print(f"  Confusion   : TP={cm.TP} FP={cm.FP} TN={cm.TN} FN={cm.FN}")

        print("\n  — Per Contamination Rate —")
        for rho, d in report.per_rate.items():
            c = d["cm"]
            print(f"  ρ={rho:.2f} | acc={c['accuracy']*100:.0f}%  "
                  f"prec={c['precision']*100:.0f}%  "
                  f"rec={c['recall']*100:.0f}%  "
                  f"FS_mean={d['fs']['mean']:.3f}")

        print("\n  — Global Decision Distribution —")
        for dec, n in sorted(report.decision_dist.items()):
            print(f"  {dec:<25} : {n}")

        print("\n  — Attack Type Detection Rates —")
        for att, d in report.per_attack_type.items():
            print(f"  {att:<30}: {d['detection_rate']*100:.1f}%  ({d['detected']}/{d['total']})")

        print("=" * 68)
