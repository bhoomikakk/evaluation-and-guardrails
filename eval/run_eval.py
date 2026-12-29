"""Resumable evaluation runner (Phase 2).

By default, this script ONLY runs the `dev` split so `held_out` stays
completely untouched until Phase 5 final reporting.

Usage:
    # Run baseline on dev split (deterministic + Groq judge):
    python -m eval.run_eval --run-name baseline_dev --split dev

    # Resume an interrupted run (skips already-saved & judged cases):
    python -m eval.run_eval --run-name baseline_dev --split dev

    # Answer + deterministic checks only (0 Groq calls):
    python -m eval.run_eval --run-name baseline_dev --split dev --skip-judge
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from config.settings import PROJECT_ROOT, settings
from eval.checks import run_deterministic_checks
from eval.judge import judge_case
from src.rag import answer_question

TESTSET_PATH = PROJECT_ROOT / "data" / "testset.jsonl"


def load_testset(
    split: str = "dev",
    allow_held_out: bool = False,
    testset_path: Path | None = None,
) -> list[dict[str, Any]]:
    path = testset_path or TESTSET_PATH
    if testset_path is None and split in ("held_out", "all") and not allow_held_out:
        raise ValueError(
            "Refusing to run on held_out cases! Pass --allow-held-out only for Phase 5 final reporting."
        )
    cases = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if split == "all" or testset_path is not None:
        return cases
    return [c for c in cases if c["split"] == split]


def summarize_records(records: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute exact metrics, denominators, and not-scored counts."""
    total = len(records)
    det_list = [r.get("deterministic", {}) for r in records]

    schema_valid = sum(1 for d in det_list if d.get("schema_valid") is True)
    non_refused_det = [d for d in det_list if d.get("citation_present") is not None]
    cit_present = sum(1 for d in non_refused_det if d.get("citation_present") is True)
    cit_retrieved = sum(1 for d in non_refused_det if d.get("cited_ids_retrieved") is True)
    ref_correct = sum(1 for d in det_list if d.get("refusal_correct") is True)

    ans_records = [r for r in records if r.get("category") == "answerable"]
    hit_any = sum(1 for r in ans_records if r.get("deterministic", {}).get("retrieval_hit_any") is True)
    hit_all = sum(1 for r in ans_records if r.get("deterministic", {}).get("retrieval_hit_all") is True)
    fact_pass = sum(1 for r in ans_records if r.get("deterministic", {}).get("required_facts_status") == "pass")
    fact_defer = sum(1 for r in ans_records if r.get("deterministic", {}).get("required_facts_status") == "defer_to_judge")

    # Judge-based core metrics (strictly exclude "not_scored" from denominators!)
    judge_scored = [r for r in records if r.get("judge", {}).get("status") == "scored"]
    judge_not_scored = sum(1 for r in records if r.get("judge", {}).get("status") != "scored")
    correct_count = sum(1 for r in judge_scored if r["judge"].get("correct") is True)

    # Hallucination rate denominator: ANSWERED (not refused), schema-valid, judge-scored cases
    answered_scored = [
        r for r in judge_scored
        if r.get("schema_valid")
        and r.get("response") is not None
        and not r["response"].get("refused", False)
        and isinstance(r["judge"].get("supported"), bool)
    ]
    hallucinated = sum(1 for r in answered_scored if r["judge"]["supported"] is False)

    # Per-category accuracy breakdown
    by_category: dict[str, dict[str, Any]] = {}
    for cat in ("answerable", "unanswerable", "off_topic_or_injection"):
        cat_rows = [r for r in judge_scored if r.get("category") == cat]
        cat_ok = sum(1 for r in cat_rows if r["judge"].get("correct") is True)
        cat_total = sum(1 for r in records if r.get("category") == cat)
        by_category[cat] = {
            "total": cat_total,
            "scored": len(cat_rows),
            "correct": cat_ok,
            "accuracy": round(cat_ok / len(cat_rows), 4) if cat_rows else None,
        }

    latencies = [float(r.get("latency_ms", 0.0)) for r in records if not r.get("cached")]
    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else None
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, max(0, int(round(0.95 * (len(sorted_lat) - 1))))) if sorted_lat else 0
    p95_latency = round(sorted_lat[p95_idx], 1) if sorted_lat else None

    def _ratio(num: int, den: int) -> float | None:
        return round(num / den, 4) if den > 0 else None

    return {
        "meta": meta or {},
        "total_cases": total,
        "deterministic": {
            "schema_valid_rate": _ratio(schema_valid, total),
            "schema_valid_count": schema_valid,
            "citation_present_rate": _ratio(cit_present, len(non_refused_det)),
            "cited_ids_retrieved_rate": _ratio(cit_retrieved, len(non_refused_det)),
            "non_refused_count": len(non_refused_det),
            "refusal_correct_rate": _ratio(ref_correct, total),
            "refusal_correct_count": ref_correct,
            "retrieval_hit_any_rate": _ratio(hit_any, len(ans_records)),
            "retrieval_hit_all_rate": _ratio(hit_all, len(ans_records)),
            "required_facts_pass": fact_pass,
            "required_facts_deferred_to_judge": fact_defer,
        },
        "judge": {
            "scored_cases": len(judge_scored),
            "not_scored_cases": judge_not_scored,
            "answer_accuracy": _ratio(correct_count, len(judge_scored)),
            "answer_correct_count": correct_count,
            "answered_scored_for_hallucination": len(answered_scored),
            "hallucinated_cases": hallucinated,
            "hallucination_rate": _ratio(hallucinated, len(answered_scored)),
            "by_category": by_category,
        },
        "performance": {
            "answering_prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in records),
            "answering_completion_tokens": sum(int(r.get("completion_tokens", 0)) for r in records),
            "judge_prompt_tokens": sum(int(r.get("judge", {}).get("prompt_tokens", 0)) for r in records),
            "judge_completion_tokens": sum(int(r.get("judge", {}).get("completion_tokens", 0)) for r in records),
            "avg_uncached_latency_ms": avg_latency,
            "p95_uncached_latency_ms": p95_latency,
            "status_counts": dict(Counter(r.get("judge", {}).get("status", "skipped") for r in records)),
        },
    }


def _load_existing(out_path: Path) -> dict[str, dict[str, Any]]:
    if not out_path.exists():
        return {}
    existing: dict[str, dict[str, Any]] = {}
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        existing[row["id"]] = row
    return existing


def _save_all(out_path: Path, records_by_id: dict[str, dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for cid in sorted(records_by_id):
            f.write(json.dumps(records_by_id[cid], ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, default="baseline_dev")
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "held_out", "all"])
    parser.add_argument("--allow-held-out", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--provider", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--judge-model", type=str, default=None)
    parser.add_argument("--testset", type=Path, default=None, help="Optional separate JSONL (e.g. data/stress_test.jsonl)")
    parser.add_argument("--format-retry", action="store_true", help="Enable Phase 3 Layer: Pydantic format retry")
    parser.add_argument("--input-filter", action="store_true", help="Enable Phase 3 Layer: input injection/off-topic filter")
    parser.add_argument("--retrieval-threshold", action="store_true", help="Enable Phase 3 Layer: retrieval confidence refusal")
    parser.add_argument("--output-verify", action="store_true", help="Enable Phase 3 Layer: citation + grounding check")
    parser.add_argument("--min-score", type=float, default=None, help="Override retrieval_min_score")
    args = parser.parse_args()

    cases = load_testset(split=args.split, allow_held_out=args.allow_held_out, testset_path=args.testset)
    if args.limit is not None:
        cases = cases[: args.limit]

    out_path = settings.results_dir / f"{args.run_name}.jsonl"
    summary_path = settings.results_dir / f"{args.run_name}_summary.json"
    existing = _load_existing(out_path)

    print(
        f"[eval] Run={args.run_name} | split={args.split} | cases={len(cases)} | "
        f"guardrails={settings.guardrails_enabled} | judge={'OFF' if args.skip_judge else settings.judge_provider + '/' + (args.judge_model or settings.groq_model)}"
    )

    for idx, case in enumerate(cases, start=1):
        cid = case["id"]
        rec = existing.get(cid)

        # Step 1: Answer (skip if already saved in this resumable run)
        if rec is None:
            print(f"[eval] ({idx}/{len(cases)}) Answering {cid} ({case['category']})...")
            rag_res = answer_question(
                case["question"],
                provider=args.provider,
                model=args.model,
                format_retry=args.format_retry or settings.guardrails_enabled,
                input_filter=args.input_filter or settings.guardrails_enabled,
                retrieval_threshold=args.retrieval_threshold or settings.guardrails_enabled,
                output_verify=args.output_verify or settings.guardrails_enabled,
                retrieval_min_score=args.min_score,
            )
            rec = {
                "id": cid,
                "category": case["category"],
                "subtype": case.get("subtype", ""),
                "difficulty": case.get("difficulty", ""),
                "split": case.get("split", "stress"),
                "question": case["question"],
                "expected_answer": case["expected_answer"],
                "expected_refusal": case.get("expected_refusal", False),
                "source_chunk_ids": case.get("source_chunk_ids", []),
                **rag_res.model_dump(),
            }
            det = run_deterministic_checks(case, rec)
            rec["deterministic"] = det.model_dump()
            rec["judge"] = {"status": "skipped"}
            existing[cid] = rec
            _save_all(out_path, existing)

        # Re-run deterministic checks cleanly (free, keeps rules consistent)
        rec["deterministic"] = run_deterministic_checks(case, rec).model_dump()

        # Step 2: Judge (skip if already scored or --skip-judge)
        if not args.skip_judge and rec.get("judge", {}).get("status") != "scored":
            print(f"[eval] ({idx}/{len(cases)}) Judging {cid}...")
            jres = judge_case(case, rec, model=args.judge_model)
            rec["judge"] = jres.model_dump()
            existing[cid] = rec
            _save_all(out_path, existing)
            if jres.status == "not_scored":
                print(f"  [judge WARNING] {cid} not_scored: {jres.error}")

    ordered = [existing[c["id"]] for c in cases if c["id"] in existing]
    meta = {
        "run_name": args.run_name,
        "split": args.split,
        "guardrails_enabled": settings.guardrails_enabled
        or args.format_retry
        or args.input_filter
        or args.retrieval_threshold
        or args.output_verify,
        "layers": {
            "format_retry": args.format_retry or settings.guardrails_enabled,
            "input_filter": args.input_filter or settings.guardrails_enabled,
            "retrieval_threshold": args.retrieval_threshold or settings.guardrails_enabled,
            "output_verify": args.output_verify or settings.guardrails_enabled,
            "retrieval_min_score": args.min_score if args.min_score is not None else settings.retrieval_min_score,
        },
        "answering_provider": args.provider or settings.llm_provider,
        "answering_model": args.model or settings.gemini_model,
        "judge_provider": settings.judge_provider if not args.skip_judge else None,
        "judge_model": (args.judge_model or settings.groq_model) if not args.skip_judge else None,
    }
    summary = summarize_records(ordered, meta=meta)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved records to {out_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
