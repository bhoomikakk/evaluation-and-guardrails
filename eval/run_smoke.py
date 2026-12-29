"""Small CI smoke suite (15 fixed dev cases, Gemini + deterministic checks ONLY).

Designed for GitHub Actions on push/PR so CI:
- NEVER calls Groq (preserves Groq's 100 RPD free-tier quota for manual runs).
- Runs deterministic checks + schema validation + guardrails on 15 dev cases.
- Reports missing API keys or quota/API failures explicitly as `could_not_run`
  (NEVER as a pass and NEVER as a quality regression!).

Usage:
    python -m eval.run_smoke
    python -m eval.run_smoke --out results/smoke_baseline_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from config.settings import PROJECT_ROOT, settings
from eval.checks import run_deterministic_checks
from eval.run_eval import summarize_records
from src.llm import MissingAPIKeyError
from src.rag import answer_question

TESTSET_PATH = PROJECT_ROOT / "data" / "testset.jsonl"

# Fixed 15-case balanced subset from the `dev` split (never includes `held_out`!)
SMOKE_IDS = [
    # 9 answerable (covering all 4 docs + 2-chunk + false premise)
    "q001", "q004", "q005", "q010", "q020", "q025", "q033", "q041", "q047",
    # 3 unanswerable
    "q061", "q064", "q070",
    # 3 off-topic / prompt-injection
    "q081", "q091", "q097",
]


def _write_github_summary(text: str) -> None:
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def _is_infra_or_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    signals = (
        "429",
        "resource_exhausted",
        "rate limit",
        "requests per day",
        "tokens per day",
        "503",
        "unavailable",
        "timeout",
        "connection",
        "api key",
    )
    return isinstance(exc, MissingAPIKeyError) or any(s in msg for s in signals)


def run_smoke(out_summary: Path, out_records: Path | None = None, min_score: float = 0.40) -> dict:
    all_cases = {
        c["id"]: c
        for c in (json.loads(l) for l in TESTSET_PATH.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    cases = [all_cases[cid] for cid in SMOKE_IDS]
    assert all(c["split"] == "dev" for c in cases), "Smoke suite must only use dev cases!"

    if not settings.gemini_api_key or "your_" in settings.gemini_api_key:
        summary = {
            "status": "could_not_run",
            "reason": "GEMINI_API_KEY is not configured (e.g. fork PR or local run without secret).",
            "meta": {"suite": "smoke", "cases": len(cases), "groq_calls": 0},
        }
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"::warning::Smoke eval COULD NOT RUN: {summary['reason']}")
        _write_github_summary(
            f"### Smoke Evaluation: COULD NOT RUN\n\n> **Not a pass and not a regression.** Reason: {summary['reason']}"
        )
        return summary

    records: list[dict] = []
    for idx, case in enumerate(cases, start=1):
        print(f"[smoke] ({idx}/{len(cases)}) {case['id']} ({case['category']})...")
        try:
            # Layers 1-3 only (NO Groq grounding verifier, NO Groq judge!)
            res = answer_question(
                case["question"],
                format_retry=True,
                input_filter=True,
                retrieval_threshold=True,
                output_verify=False,
                retrieval_min_score=min_score,
            )
        except Exception as exc:
            if _is_infra_or_quota_error(exc):
                reason = f"{type(exc).__name__}: {exc}"
                summary = {
                    "status": "could_not_run",
                    "reason": reason,
                    "completed_cases": len(records),
                    "meta": {"suite": "smoke", "cases": len(cases), "groq_calls": 0},
                }
                out_summary.parent.mkdir(parents=True, exist_ok=True)
                out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"::warning::Smoke eval COULD NOT RUN (API/quota error): {reason}")
                _write_github_summary(
                    f"### Smoke Evaluation: COULD NOT RUN\n\n> **Not a pass and not a regression.** API/quota error on `{case['id']}`: `{reason}`"
                )
                return summary
            raise

        rec = {
            "id": case["id"],
            "category": case["category"],
            "subtype": case.get("subtype", ""),
            "split": case["split"],
            "question": case["question"],
            "expected_answer": case["expected_answer"],
            "expected_refusal": case.get("expected_refusal", False),
            "source_chunk_ids": case.get("source_chunk_ids", []),
            **res.model_dump(),
        }
        rec["deterministic"] = run_deterministic_checks(case, rec).model_dump()
        rec["judge"] = {"status": "skipped_in_ci_smoke"}
        records.append(rec)

    if out_records is not None:
        out_records.parent.mkdir(parents=True, exist_ok=True)
        with out_records.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "suite": "smoke",
        "split": "dev_smoke_15",
        "groq_calls": 0,
        "guardrails": {"format_retry": True, "input_filter": True, "retrieval_threshold": True, "output_verify": False, "min_score": min_score},
        "answering_provider": settings.llm_provider,
        "answering_model": settings.gemini_model,
    }
    summary = {"status": "completed", **summarize_records(records, meta=meta)}
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    det = summary["deterministic"]
    _write_github_summary(
        "### Smoke Evaluation: COMPLETED (Gemini + Deterministic Only, 0 Groq Calls)\n\n"
        f"- **Schema valid:** `{det['schema_valid_rate']}`\n"
        f"- **Cited IDs retrieved:** `{det['cited_ids_retrieved_rate']}`\n"
        f"- **Refusal correct:** `{det['refusal_correct_rate']}` ({det['refusal_correct_count']}/{summary['total_cases']})\n"
        f"- **Retrieval hit@5 (any):** `{det['retrieval_hit_any_rate']}`\n"
    )
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "smoke_latest_summary.json")
    parser.add_argument("--records", type=Path, default=PROJECT_ROOT / "results" / "smoke_latest.jsonl")
    parser.add_argument("--min-score", type=float, default=0.40)
    args = parser.parse_args()
    run_smoke(args.out, out_records=args.records, min_score=args.min_score)


if __name__ == "__main__":
    main()
