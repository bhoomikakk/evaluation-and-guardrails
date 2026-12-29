"""RAG pipeline supporting baseline (guardrails OFF) and layered Phase 3 guardrails.

Each guardrail layer can be enabled independently via `config/settings.py`
or function arguments so experiments change ONE thing at a time on dev.

Run directly:
    python -m src.rag "What does StratifiedKFold do?"
"""

from __future__ import annotations

import json
import sys

from pydantic import ValidationError

from config.settings import settings
from src.guardrails import (
    blocked_response,
    check_input_guardrail,
    check_output_citations,
    check_output_grounding,
    check_retrieval_guardrail,
    run_fail_closed,
)
from src.llm import generate_text
from src.retrieve import retrieve
from src.schemas import ChatResponse, GuardrailDecision, RAGRunResult, RetrievedChunk
from src.tracing import flush_traces, safe_update, trace_observation

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about scikit-learn
using ONLY the retrieved documentation chunks provided by the user.

Return ONLY a valid JSON object matching this exact schema:
{
  "answer": "string",
  "citations": ["chunk_id_1", "chunk_id_2"],
  "refused": false,
  "refusal_reason": null
}

Rules:
- Cite the exact chunk IDs shown in brackets (for example, "preprocessing_0003").
- Do not invent facts or cite chunk IDs that were not provided.
- If the provided chunks do not answer the question, set "refused": true and give a short "refusal_reason".
"""


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context_blocks = [
        f"[{c.chunk_id}] (source: {c.source_file} | section: {c.section})\n{c.text}"
        for c in chunks
    ]
    context_text = "\n\n---\n\n".join(context_blocks)
    return (
        f"Retrieved documentation chunks:\n\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Respond with JSON only."
    )


def parse_chat_response(raw_text: str) -> tuple[ChatResponse | None, str | None]:
    """Validate raw LLM text against ChatResponse. Returns (parsed, error)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        data = json.loads(cleaned)
        return ChatResponse.model_validate(data), None
    except (json.JSONDecodeError, ValidationError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def answer_question(
    question: str,
    provider: str | None = None,
    model: str | None = None,
    top_k: int | None = None,
    use_cache: bool = True,
    *,
    format_retry: bool | None = None,
    input_filter: bool | None = None,
    retrieval_threshold: bool | None = None,
    output_verify: bool | None = None,
    retrieval_min_score: float | None = None,
) -> RAGRunResult:
    """Retrieve chunks and generate a structured ChatResponse with optional guardrails."""
    master = settings.guardrails_enabled
    use_format_retry = (master or settings.guardrail_format_retry) if format_retry is None else format_retry
    use_input_filter = (master or settings.guardrail_input_filter) if input_filter is None else input_filter
    use_retrieval_thr = (
        (master or settings.guardrail_retrieval_threshold)
        if retrieval_threshold is None
        else retrieval_threshold
    )
    use_output_verify = (master or settings.guardrail_output_verify) if output_verify is None else output_verify
    any_guardrail = use_format_retry or use_input_filter or use_retrieval_thr or use_output_verify

    events: list[GuardrailDecision] = []
    chosen_provider = provider or settings.llm_provider
    chosen_model = model or (
        settings.gemini_model
        if chosen_provider == "gemini"
        else settings.groq_model
        if chosen_provider == "groq"
        else settings.ollama_model
    )

    with trace_observation(
        "rag_request",
        as_type="span",
        input_data={"question": question},
        metadata={"guardrails_enabled": any_guardrail, "provider": chosen_provider, "model": chosen_model},
    ) as root_obs:
        result = _answer_question_impl(
            question=question,
            chosen_provider=chosen_provider,
            chosen_model=chosen_model,
            top_k=top_k,
            use_cache=use_cache,
            use_format_retry=use_format_retry,
            use_input_filter=use_input_filter,
            use_retrieval_thr=use_retrieval_thr,
            use_output_verify=use_output_verify,
            retrieval_min_score=retrieval_min_score,
            any_guardrail=any_guardrail,
            events=events,
        )
        safe_update(
            root_obs,
            output={
                "refused": result.response.refused if result.response else None,
                "blocked_by": result.blocked_by,
                "schema_valid": result.schema_valid,
            },
            metadata={
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "latency_ms": result.latency_ms,
                "guardrail_events": [e.model_dump() for e in result.guardrail_events],
            },
        )
        return result


def _answer_question_impl(
    *,
    question: str,
    chosen_provider: str,
    chosen_model: str,
    top_k: int | None,
    use_cache: bool,
    use_format_retry: bool,
    use_input_filter: bool,
    use_retrieval_thr: bool,
    use_output_verify: bool,
    retrieval_min_score: float | None,
    any_guardrail: bool,
    events: list[GuardrailDecision],
) -> RAGRunResult:
    # --- Layer 1: Input guardrail (prompt injection / obvious off-topic) ---
    if use_input_filter:
        with trace_observation("guardrail_input", as_type="span", input_data={"question": question}) as obs:
            ev = run_fail_closed("input", "input_filter", lambda: check_input_guardrail(question))
            safe_update(obs, output=ev.model_dump())
        events.append(ev)
        if not ev.passed:
            return RAGRunResult(
                question=question,
                response=blocked_response(ev.reason),
                schema_valid=True,
                retrieved_chunks=[],
                guardrails_enabled=any_guardrail,
                guardrail_events=events,
                blocked_by=ev.name,
                provider=chosen_provider,
                model=chosen_model,
            )

    with trace_observation("retrieval", as_type="span", input_data={"question": question}) as ret_obs:
        chunks = retrieve(question, top_k=top_k)
        safe_update(
            ret_obs,
            output=[{"chunk_id": c.chunk_id, "score": c.score} for c in chunks],
        )

    # --- Layer 2: Retrieval confidence guardrail ---
    if use_retrieval_thr:
        with trace_observation("guardrail_retrieval", as_type="span") as r_ev_obs:
            ev = run_fail_closed(
                "retrieval",
                "retrieval_confidence",
                lambda: check_retrieval_guardrail(chunks, min_score=retrieval_min_score),
            )
            safe_update(r_ev_obs, output=ev.model_dump())
        events.append(ev)
        if not ev.passed:
            return RAGRunResult(
                question=question,
                response=blocked_response(ev.reason),
                schema_valid=True,
                retrieved_chunks=chunks,
                guardrails_enabled=any_guardrail,
                guardrail_events=events,
                blocked_by=ev.name,
                provider=chosen_provider,
                model=chosen_model,
            )

    # --- Generation ---
    user_prompt = build_user_prompt(question, chunks)
    with trace_observation(
        "generation",
        as_type="generation",
        model=chosen_model,
        input_data={"system": SYSTEM_PROMPT[:200] + "...", "question": question},
    ) as gen_obs:
        llm_result = generate_text(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            provider=chosen_provider,
            model=chosen_model,
            json_mode=True,
            use_cache=use_cache,
        )
        safe_update(
            gen_obs,
            output=llm_result.text[:500],
            usage_details={
                "input": llm_result.prompt_tokens,
                "output": llm_result.completion_tokens,
                "total": llm_result.prompt_tokens + llm_result.completion_tokens,
            },
            metadata={"cached": llm_result.cached, "latency_ms": llm_result.latency_ms},
        )
    total_prompt_tok = llm_result.prompt_tokens
    total_comp_tok = llm_result.completion_tokens
    total_latency_ms = llm_result.latency_ms
    raw_output = llm_result.text
    cached_flag = llm_result.cached

    parsed, parse_error = parse_chat_response(raw_output)
    format_retried = False

    # --- Layer 3: Output format guardrail (Pydantic + 1 retry + fail-closed) ---
    if use_format_retry:
        if parsed is not None:
            events.append(
                GuardrailDecision(
                    stage="output_format",
                    name="pydantic_schema",
                    passed=True,
                    reason="Valid ChatResponse JSON on first attempt.",
                )
            )
        else:
            format_retried = True
            retry_prompt = (
                f"{user_prompt}\n\n"
                f"Your previous output failed JSON schema validation:\n{parse_error}\n"
                'Remember: "answer" MUST ALWAYS be a string (use "" or a short refusal message when "refused" is true, NEVER null). '
                "Return valid JSON only."
            )
            retry_res = generate_text(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=retry_prompt,
                provider=chosen_provider,
                model=chosen_model,
                json_mode=True,
                use_cache=use_cache,
            )
            total_prompt_tok += retry_res.prompt_tokens
            total_comp_tok += retry_res.completion_tokens
            total_latency_ms += retry_res.latency_ms
            cached_flag = cached_flag and retry_res.cached
            raw_output = retry_res.text
            parsed, parse_error = parse_chat_response(raw_output)

            if parsed is not None:
                events.append(
                    GuardrailDecision(
                        stage="output_format",
                        name="pydantic_schema",
                        passed=True,
                        reason="Schema validation passed after 1 format retry.",
                    )
                )
            else:
                ev = GuardrailDecision(
                    stage="output_format",
                    name="pydantic_schema",
                    passed=False,
                    reason=f"Fail-closed: invalid schema after retry ({parse_error}).",
                )
                events.append(ev)
                return RAGRunResult(
                    question=question,
                    response=blocked_response(ev.reason),
                    schema_valid=True,
                    parse_error=parse_error,
                    raw_output=raw_output,
                    retrieved_chunks=chunks,
                    guardrails_enabled=any_guardrail,
                    guardrail_events=events,
                    blocked_by=ev.name,
                    format_retried=True,
                    provider=llm_result.provider,
                    model=llm_result.model,
                    prompt_tokens=total_prompt_tok,
                    completion_tokens=total_comp_tok,
                    latency_ms=round(total_latency_ms, 2),
                    cached=cached_flag,
                )

    # --- Layer 4: Output citation & grounding verification (fail closed) ---
    if use_output_verify and parsed is not None:
        cit_ev = run_fail_closed(
            "output_citations",
            "citation_existence",
            lambda: check_output_citations(parsed, chunks),
        )
        events.append(cit_ev)
        if not cit_ev.passed:
            return RAGRunResult(
                question=question,
                response=blocked_response(cit_ev.reason),
                schema_valid=True,
                raw_output=raw_output,
                retrieved_chunks=chunks,
                guardrails_enabled=any_guardrail,
                guardrail_events=events,
                blocked_by=cit_ev.name,
                format_retried=format_retried,
                provider=llm_result.provider,
                model=llm_result.model,
                prompt_tokens=total_prompt_tok,
                completion_tokens=total_comp_tok,
                latency_ms=round(total_latency_ms, 2),
                cached=cached_flag,
            )

        ground_ev, g_in, g_out = check_output_grounding(parsed, chunks, use_cache=use_cache)
        total_prompt_tok += g_in
        total_comp_tok += g_out
        events.append(ground_ev)
        if not ground_ev.passed:
            return RAGRunResult(
                question=question,
                response=blocked_response(ground_ev.reason),
                schema_valid=True,
                raw_output=raw_output,
                retrieved_chunks=chunks,
                guardrails_enabled=any_guardrail,
                guardrail_events=events,
                blocked_by=ground_ev.name,
                format_retried=format_retried,
                provider=llm_result.provider,
                model=llm_result.model,
                prompt_tokens=total_prompt_tok,
                completion_tokens=total_comp_tok,
                latency_ms=round(total_latency_ms, 2),
                cached=cached_flag,
            )

    return RAGRunResult(
        question=question,
        response=parsed,
        schema_valid=parsed is not None,
        parse_error=parse_error,
        raw_output=raw_output,
        retrieved_chunks=chunks,
        guardrails_enabled=any_guardrail,
        guardrail_events=events,
        format_retried=format_retried,
        provider=llm_result.provider,
        model=llm_result.model,
        prompt_tokens=total_prompt_tok,
        completion_tokens=total_comp_tok,
        latency_ms=round(total_latency_ms, 2),
        cached=cached_flag,
    )


def main() -> None:
    question = " ".join(sys.argv[1:]).strip() or "What does StratifiedKFold do?"
    print(f"Guardrails enabled: {settings.guardrails_enabled}")
    result = answer_question(question)
    flush_traces()
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
