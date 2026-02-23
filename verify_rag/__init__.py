"""
verify_rag — VERIFY-RAG: Anti-Sycophancy RAG Pipeline
======================================================
A training-free, modular framework to detect and mitigate contextual
sycophancy in Retrieval-Augmented Generation systems.

Modules:
    config                — Hyperparameter dataclasses
    math_primitives       — Pure mathematical functions
    retrieval_scorer      — RQS: Retrieval Quality Scorer
    consistency_verifier  — FCV: Factual Consistency Verifier
    arbitration           — CAM: Context Arbitration Module
    simulator             — Hostile Retrieval Simulator
    pipeline              — Main orchestrator
    evaluator             — Statistical evaluation engine

Quick start:
    from verify_rag.simulator import HostileRetrievalSimulator
    from verify_rag.pipeline  import VerifyRAGPipeline
    from verify_rag.evaluator import BenchmarkEvaluator

    sim     = HostileRetrievalSimulator()
    pipe    = VerifyRAGPipeline()
    results = pipe.run_all(sim.all_cases())
    report  = BenchmarkEvaluator().evaluate(results)
    BenchmarkEvaluator().print_summary(report)
"""

__version__ = "1.0.0"
__author__  = "VERIFY-RAG Research"
