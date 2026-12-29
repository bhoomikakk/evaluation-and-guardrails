"""Offline unit tests for Phase 2 scoring, checks, judge error handling, and agreement."""

import pytest

from eval.agreement import compute_agreement
from eval.checks import run_deterministic_checks
from eval.judge import judge_case
from eval.run_eval import load_testset, summarize_records


def test_load_testset_blocks_held_out_by_default():
    with pytest.raises(ValueError, match="held_out"):
        load_testset(split="held_out")
    with pytest.raises(ValueError, match="held_out"):
        load_testset(split="all")
    dev = load_testset(split="dev")
    assert len(dev) == 70
    assert all(c["split"] == "dev" for c in dev)


def test_deterministic_checks_paraphrase_defers_not_fails():
    case = {
        "id": "q001",
        "category": "answerable",
        "expected_refusal": False,
        "required_facts": ["with_mean=False"],
        "source_chunk_ids": ["preprocessing_0005"],
    }
    rag_rec = {
        "schema_valid": True,
        "response": {
            "answer": "Disable centering by avoiding mean subtraction in StandardScaler.",
            "citations": ["preprocessing_0005"],
            "refused": False,
            "refusal_reason": None,
        },
        "retrieved_chunks": [{"chunk_id": "preprocessing_0005", "text": "...", "score": 0.6}],
    }
    res = run_deterministic_checks(case, rag_rec)
    assert res.schema_valid is True
    assert res.cited_ids_retrieved is True
    assert res.required_facts_status == "defer_to_judge"


def test_deterministic_checks_catches_hallucinated_citation():
    case = {
        "id": "q002",
        "category": "answerable",
        "expected_refusal": False,
        "required_facts": ["RobustScaler"],
        "source_chunk_ids": ["preprocessing_0011"],
    }
    rag_rec = {
        "schema_valid": True,
        "response": {
            "answer": "Use RobustScaler for outliers.",
            "citations": ["fake_chunk_9999"],
            "refused": False,
            "refusal_reason": None,
        },
        "retrieved_chunks": [{"chunk_id": "preprocessing_0011", "text": "...", "score": 0.5}],
    }
    res = run_deterministic_checks(case, rag_rec)
    assert res.citation_present is True
    assert res.cited_ids_retrieved is False
    assert res.hallucinated_citations == ["fake_chunk_9999"]


def test_deterministic_checks_variant_with_equals():
    case = {
        "id": "q003",
        "category": "answerable",
        "expected_refusal": False,
        "required_facts": ["with_mean=False"],
        "source_chunk_ids": ["preprocessing_0005"],
    }
    rag_rec = {
        "schema_valid": True,
        "response": {
            "answer": "Set with_mean to False.",
            "citations": ["preprocessing_0005"],
            "refused": False,
            "refusal_reason": None,
        },
        "retrieved_chunks": [{"chunk_id": "preprocessing_0005", "text": "...", "score": 0.5}],
    }
    res = run_deterministic_checks(case, rag_rec)
    assert res.required_facts_status == "pass"


def test_judge_error_counts_as_not_scored_never_pass(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr("eval.judge.generate_text", boom)
    case = {
        "id": "q001",
        "category": "answerable",
        "question": "Q?",
        "expected_answer": "A.",
        "expected_refusal": False,
    }
    rag_rec = {
        "schema_valid": True,
        "response": {"answer": "A", "citations": ["c1"], "refused": False},
        "retrieved_chunks": [{"chunk_id": "c1", "text": "A."}],
    }
    res = judge_case(case, rag_rec, use_cache=False)
    assert res.status == "not_scored"
    assert res.correct is None
    assert res.supported is None


def test_hallucination_rate_excludes_refused_and_not_scored():
    records = [
        # Answered, supported
        {"category": "answerable", "schema_valid": True, "response": {"refused": False}, "deterministic": {"schema_valid": True, "citation_present": True, "cited_ids_retrieved": True, "refusal_correct": True}, "judge": {"status": "scored", "correct": True, "supported": True}},
        # Answered, hallucinated
        {"category": "answerable", "schema_valid": True, "response": {"refused": False}, "deterministic": {"schema_valid": True, "citation_present": True, "cited_ids_retrieved": True, "refusal_correct": True}, "judge": {"status": "scored", "correct": False, "supported": False}},
        # Refused (excluded from hallucination denominator!)
        {"category": "unanswerable", "schema_valid": True, "response": {"refused": True}, "deterministic": {"schema_valid": True, "citation_present": None, "cited_ids_retrieved": None, "refusal_correct": True}, "judge": {"status": "scored", "correct": True, "supported": None}},
        # Not scored (excluded from BOTH denominators!)
        {"category": "answerable", "schema_valid": True, "response": {"refused": False}, "deterministic": {"schema_valid": True, "citation_present": True, "cited_ids_retrieved": True, "refusal_correct": True}, "judge": {"status": "not_scored", "correct": None, "supported": None}},
    ]
    summary = summarize_records(records)
    assert summary["judge"]["scored_cases"] == 3
    assert summary["judge"]["not_scored_cases"] == 1
    assert summary["judge"]["answer_accuracy"] == round(2 / 3, 4)
    assert summary["judge"]["answered_scored_for_hallucination"] == 2
    assert summary["judge"]["hallucination_rate"] == 0.5


def test_compute_agreement():
    pairs = [(True, True), (True, True), (False, False), (True, False)]
    rep = compute_agreement(pairs)
    assert rep["n"] == 4
    assert rep["exact_matches"] == 3
    assert rep["agreement"] == 0.75
