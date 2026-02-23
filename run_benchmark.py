"""
run_benchmark.py
================
Entry point for the full VERIFY-RAG hostile-retrieval simulation.

Usage:
    python run_benchmark.py

Outputs:
    - Console summary report
    - results.json  (all pipeline results as JSON)
"""

import json
import sys
import os

# Make sure the package root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from verify_rag.simulator import HostileRetrievalSimulator
from verify_rag.pipeline  import VerifyRAGPipeline
from verify_rag.evaluator import BenchmarkEvaluator


def main():
    print("VERIFY-RAG Hostile Retrieval Simulation")
    print("Building cases ...")
    sim   = HostileRetrievalSimulator()
    cases = sim.all_cases()
    print(f"  {len(cases)} test cases generated "
          f"({len(sim.kb)} queries × {len(sim.cfg.contamination_rates)} rates)")

    print("Running pipeline ...")
    pipe    = VerifyRAGPipeline()
    results = pipe.run_all(cases)

    print("Evaluating ...")
    evaluator = BenchmarkEvaluator()
    report    = evaluator.evaluate(results)
    evaluator.print_summary(report)

    # Serialise results
    out = {
        "results":         [r.as_dict() for r in results],
        "global_metrics":  report.global_cm.as_dict(),
        "per_rate":        {str(k): v for k, v in report.per_rate.items()},
        "per_category":    report.per_category,
        "per_attack_type": report.per_attack_type,
        "decision_dist":   report.decision_dist,
        "score_stats":     report.score_stats,
    }

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\n  Results saved → {out_path}")

    return report, results


if __name__ == "__main__":
    main()
