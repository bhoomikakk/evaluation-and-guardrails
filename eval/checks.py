"""Deterministic evaluation checks (run before any LLM judge; 0 API calls).

Important design choice for `required_facts`:
- Missing a verbatim phrase never auto-fails a correct paraphrase.
- Checks normalize case/whitespace/punctuation and allow accepted variants.
- When all facts match -> "pass". When any is missing -> "defer_to_judge".
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field


def _normalize(text: str) -> str:
    """Lowercase, collapse whitespace, strip common markdown backticks/quotes."""
    text = text.lower().replace("`", "").replace("'", "").replace('"', "")
    text = re.sub(r"\s*=\s*", "=", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _fact_matches(fact: str | list[str], answer_norm: str) -> bool:
    """Check whether a fact string or any accepted variant list appears in answer."""
    variants = fact if isinstance(fact, list) else [fact]
    for variant in variants:
        v_norm = _normalize(variant)
        if not v_norm:
            continue
        if v_norm in answer_norm:
            return True
        # Also allow underscores/spaces/equals written conversationally (e.g. "with_mean set to false")
        if "=" in v_norm:
            left, right = v_norm.split("=", 1)
            if left in answer_norm and right in answer_norm:
                return True
        # Allow word-token match for short identifiers split across prose
        tokens = re.findall(r"[a-z0-9_.]+", v_norm)
        if len(tokens) > 1 and all(tok in answer_norm for tok in tokens):
            return True
    return False


class DeterministicResult(BaseModel):
    schema_valid: bool
    citation_present: bool | None = None
    cited_ids_retrieved: bool | None = None
    hallucinated_citations: list[str] = Field(default_factory=list)
    refusal_correct: bool | None = None
    required_facts_status: str = "n/a"  # "pass" | "defer_to_judge" | "n/a"
    matched_facts: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    retrieval_hit_any: bool | None = None
    retrieval_hit_all: bool | None = None


def run_deterministic_checks(case: dict[str, Any], rag_record: dict[str, Any]) -> DeterministicResult:
    """Evaluate one RAG record against a test case using only deterministic rules."""
    schema_valid = bool(rag_record.get("schema_valid", False))
    response = rag_record.get("response")
    retrieved_ids = {c["chunk_id"] for c in rag_record.get("retrieved_chunks", [])}
    source_ids = list(case.get("source_chunk_ids", []))

    hit_any: bool | None = None
    hit_all: bool | None = None
    if source_ids:
        hit_any = any(sid in retrieved_ids for sid in source_ids)
        hit_all = all(sid in retrieved_ids for sid in source_ids)

    if not schema_valid or response is None:
        return DeterministicResult(
            schema_valid=False,
            citation_present=False,
            cited_ids_retrieved=False,
            refusal_correct=False,
            required_facts_status="n/a",
            retrieval_hit_any=hit_any,
            retrieval_hit_all=hit_all,
        )

    refused = bool(response.get("refused", False))
    expected_refusal = bool(case.get("expected_refusal", False))
    citations = list(response.get("citations", []))
    answer_text = str(response.get("answer", ""))

    refusal_correct = refused == expected_refusal

    if refused:
        citation_present = None
        cited_ids_retrieved = None
        hallucinated: list[str] = []
    else:
        citation_present = len(citations) > 0
        hallucinated = [cid for cid in citations if cid not in retrieved_ids]
        cited_ids_retrieved = len(citations) > 0 and len(hallucinated) == 0

    req_status = "n/a"
    matched: list[str] = []
    missing: list[str] = []
    if case.get("category") == "answerable":
        raw_facts = case.get("required_facts", [])
        if refused:
            req_status = "defer_to_judge"
            missing = [str(f) for f in raw_facts]
        elif raw_facts:
            ans_norm = _normalize(answer_text)
            for fact in raw_facts:
                label = fact[0] if isinstance(fact, list) else str(fact)
                if _fact_matches(fact, ans_norm):
                    matched.append(label)
                else:
                    missing.append(label)
            req_status = "pass" if not missing else "defer_to_judge"

    return DeterministicResult(
        schema_valid=True,
        citation_present=citation_present,
        cited_ids_retrieved=cited_ids_retrieved,
        hallucinated_citations=hallucinated,
        refusal_correct=refusal_correct,
        required_facts_status=req_status,
        matched_facts=matched,
        missing_facts=missing,
        retrieval_hit_any=hit_any,
        retrieval_hit_all=hit_all,
    )
