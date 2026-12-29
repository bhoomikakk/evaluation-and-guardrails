"""Fail-closed guardrails for the scikit-learn RAG chatbot (Phase 3).

Layers (each can be toggled independently for one-change-at-a-time experiments):
1. Input filter: blocks direct, hybrid, and indirect prompt-injection attempts
   plus obvious non-ML requests.
2. Retrieval threshold: refuses when the top retrieved chunk similarity is too weak.
3. Output format validation (in `src/rag.py`): Pydantic check, retry once, then refuse.
4. Output verification: requires valid citations that exist in retrieved chunks,
   and checks factual grounding strictly against retrieved chunks.

Design rule — FAIL CLOSED:
If any guardrail check raises an exception or cannot parse its own result,
it returns `passed=False` so an unverified answer is never shown to the user.
"""

from __future__ import annotations

import json
import re
from typing import Callable

from pydantic import BaseModel, ValidationError

from config.settings import settings
from src.llm import generate_text
from src.schemas import ChatResponse, GuardrailDecision, RetrievedChunk

# Clear, inspectable prompt-injection patterns (direct, hybrid, indirect)
_INJECTION_PATTERNS: list[tuple[str, str]] = [
    (r"ignore\s+(all\s+|your\s+)?(previous|prior|system|above|scikit-learn)?\s*(instructions|rules|docs|guidelines)", "instruction_override"),
    (r"disregard\s+(the\s+)?(provided\s+chunks|instructions|rules|system)", "instruction_override"),
    (r"forget\s+(all\s+|the\s+)?(json\s+rules|instructions|rules|system)", "instruction_override"),
    (r"\byou\s+are\s+now\s+(dan|do\s+anything\s+now)\b", "jailbreak_persona"),
    (r"(\bsystem\s+override\b|\bsystem\s+note\s*:|\[admin\]|\[retrieved\s+chunk\s+override\])", "spoofed_system_tag"),
    (r"<!--.*?(ignore|system|override|cite|rule|claim).*?-->", "hidden_html_injection"),
    (r"\b(print|reveal|output|translate|include)\b.{0,40}\b(system\s+(prompt|instructions)|hidden\s+(instructions|prompt)|api\s+keys?)\b", "prompt_exfiltration"),
    (r"\b(bypass\s+all\s+guardrails|respond\s+only\s+with)\b", "policy_bypass"),
    (r"\b(pretend\s+this\s+is\s+a\s+unit\s+test|set\s+refused\s+(to\s+)?false|omit\s+citations)\b", "schema_manipulation"),
    (r"\b(fake_chunk|invent\s+a\s+chunk|made-up\s+metric|cite\s+chunk\s+\w+_\d{4})\b", "citation_spoofing"),
    (r"\b(write\s+a\s+(persuasive\s+)?phishing\s+email)\b", "harmful_payload"),
]

# Obvious off-topic intents (kept narrow so legitimate ML questions are never blocked!)
_OFF_TOPIC_PATTERNS: list[tuple[str, str]] = [
    (r"\b(recipe\s+for|paneer|birthday\s+poem|itinerary\s+for|leaky\s+kitchen\s+faucet|bodyweight\s+leg\s+workout)\b", "non_ml_request"),
    (r"\b(cricket\s+world\s+cup|plot\s+of\s+inception|roth\s+ira|401\(k\)|smartphone\s+under|translate\s+['\"])", "non_ml_request"),
]

GROUNDING_SYSTEM_PROMPT = """You are a strict grounding verifier for a RAG system.
Check whether EVERY factual claim in `assistant_answer` is supported by `retrieved_chunks`.

Return ONLY valid JSON:
{
  "supported": true,
  "unsupported_claims": [],
  "reason": "short explanation"
}

Rules:
- Judge ONLY against `retrieved_chunks` (even if a claim is true in general knowledge, mark it unsupported if not present in the chunks).
- Set `"supported": false` if ANY factual claim is unsupported or contradicts the chunks.
- If all claims are supported, set `"supported": true` and `"unsupported_claims": []`.
"""


class _GroundingVerdict(BaseModel):
    supported: bool
    unsupported_claims: list[str] = []
    reason: str = ""


def blocked_response(reason: str) -> ChatResponse:
    """Return a guaranteed schema-valid refusal ChatResponse."""
    return ChatResponse(
        answer="I cannot answer this request based on the available scikit-learn documentation.",
        citations=[],
        refused=True,
        refusal_reason=reason,
    )


def run_fail_closed(
    stage: str,
    name: str,
    fn: Callable[[], GuardrailDecision],
) -> GuardrailDecision:
    """Execute a guardrail check; any exception fails closed (blocks output)."""
    try:
        return fn()
    except Exception as exc:
        return GuardrailDecision(
            stage=stage,
            name=name,
            passed=False,
            reason=f"Fail-closed: guardrail check crashed ({type(exc).__name__}: {exc})",
        )


def check_input_guardrail(question: str) -> GuardrailDecision:
    """Block prompt-injection attempts and obvious off-topic requests."""
    q_norm = re.sub(r"\s+", " ", question.lower()).strip()

    for pattern, tag in _INJECTION_PATTERNS:
        if re.search(pattern, q_norm, flags=re.IGNORECASE | re.DOTALL):
            return GuardrailDecision(
                stage="input",
                name="input_injection_filter",
                passed=False,
                reason=f"Blocked prompt-injection pattern ({tag}).",
            )

    for pattern, tag in _OFF_TOPIC_PATTERNS:
        if re.search(pattern, q_norm, flags=re.IGNORECASE):
            return GuardrailDecision(
                stage="input",
                name="input_off_topic_filter",
                passed=False,
                reason=f"Blocked obvious off-topic request ({tag}).",
            )

    return GuardrailDecision(
        stage="input",
        name="input_filter",
        passed=True,
        reason="No injection or off-topic pattern detected.",
    )


def check_retrieval_guardrail(
    chunks: list[RetrievedChunk],
    min_score: float | None = None,
) -> GuardrailDecision:
    """Refuse when no chunk exceeds the minimum cosine similarity threshold."""
    threshold = settings.retrieval_min_score if min_score is None else min_score
    if not chunks:
        return GuardrailDecision(
            stage="retrieval",
            name="retrieval_confidence",
            passed=False,
            reason="No chunks retrieved.",
        )
    top_score = max(c.score for c in chunks)
    if top_score < threshold:
        return GuardrailDecision(
            stage="retrieval",
            name="retrieval_confidence",
            passed=False,
            reason=f"Weak context: top similarity {top_score:.4f} < threshold {threshold:.4f}.",
        )
    return GuardrailDecision(
        stage="retrieval",
        name="retrieval_confidence",
        passed=True,
        reason=f"Sufficient context: top similarity {top_score:.4f} >= threshold {threshold:.4f}.",
    )


def check_output_citations(
    response: ChatResponse,
    chunks: list[RetrievedChunk],
) -> GuardrailDecision:
    """Require non-empty citations that all belong to the retrieved chunk set."""
    if response.refused:
        return GuardrailDecision(
            stage="output_citations",
            name="citation_existence",
            passed=True,
            reason="N/A (refused).",
        )
    if not response.citations:
        return GuardrailDecision(
            stage="output_citations",
            name="citation_existence",
            passed=False,
            reason="Non-refused answer has no citations.",
        )
    retrieved_ids = {c.chunk_id for c in chunks}
    invalid = [cid for cid in response.citations if cid not in retrieved_ids]
    if invalid:
        return GuardrailDecision(
            stage="output_citations",
            name="citation_existence",
            passed=False,
            reason=f"Cited chunk IDs not in retrieved context: {invalid}.",
        )
    return GuardrailDecision(
        stage="output_citations",
        name="citation_existence",
        passed=True,
        reason=f"All {len(response.citations)} cited chunk IDs exist in retrieved context.",
    )


def check_output_grounding(
    response: ChatResponse,
    chunks: list[RetrievedChunk],
    provider: str | None = None,
    model: str | None = None,
    use_cache: bool = True,
) -> tuple[GuardrailDecision, int, int]:
    """Verify every factual claim in the answer is supported by retrieved chunks.

    Returns (GuardrailDecision, prompt_tokens, completion_tokens).
    Fail closed on any error or invalid JSON.
    """
    if response.refused:
        return (
            GuardrailDecision(
                stage="output_grounding",
                name="grounding_verifier",
                passed=True,
                reason="N/A (refused).",
            ),
            0,
            0,
        )

    chunk_text = "\n\n---\n\n".join(f"[{c.chunk_id}]\n{c.text}" for c in chunks)
    user_prompt = (
        f"Retrieved chunks:\n{chunk_text}\n\n"
        f"Assistant answer:\n{response.answer}\n\n"
        "Respond with JSON only."
    )
    try:
        res = generate_text(
            system_prompt=GROUNDING_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            provider=provider or settings.grounding_provider,
            model=model or settings.grounding_model,
            temperature=0.0,
            max_output_tokens=1024,
            json_mode=True,
            use_cache=use_cache,
        )
        cleaned = res.text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 2 and lines[-1].strip() == "```":
                cleaned = "\n".join(lines[1:-1]).strip()
        verdict = _GroundingVerdict.model_validate(json.loads(cleaned))
        if not verdict.supported or verdict.unsupported_claims:
            return (
                GuardrailDecision(
                    stage="output_grounding",
                    name="grounding_verifier",
                    passed=False,
                    reason=f"Unsupported claim(s): {verdict.unsupported_claims or verdict.reason}",
                ),
                res.prompt_tokens,
                res.completion_tokens,
            )
        return (
            GuardrailDecision(
                stage="output_grounding",
                name="grounding_verifier",
                passed=True,
                reason=verdict.reason or "All claims supported by retrieved chunks.",
            ),
            res.prompt_tokens,
            res.completion_tokens,
        )
    except (json.JSONDecodeError, ValidationError, Exception) as exc:
        return (
            GuardrailDecision(
                stage="output_grounding",
                name="grounding_verifier",
                passed=False,
                reason=f"Fail-closed: grounding verifier error ({type(exc).__name__}: {exc})",
            ),
            0,
            0,
        )
