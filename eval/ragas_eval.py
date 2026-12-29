"""Per-case resumable Ragas evaluation using Groq + local embeddings.

Note on free-tier quota:
Ragas makes multiple LLM calls per case (4-8+ calls for all 4 metrics).
This script checkpoints each case immediately to JSONL so hitting a 429 or
daily quota stops cleanly and resumes the next day with zero wasted calls.
Errors are always saved as null (never 0 or 1).

Run with:
    python -m eval.ragas_eval --run results/baseline_dev.jsonl --limit 10
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from config.settings import settings


def _clean_score(value) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, 4)


def run_ragas_for_file(
    run_path: Path,
    out_path: Path | None = None,
    limit: int | None = None,
    model: str | None = None,
) -> Path:
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is required to run Ragas with Groq.")

    from datasets import Dataset
    from langchain_huggingface import HuggingFaceEmbeddings
    from openai import AsyncOpenAI
    from ragas import evaluate
    from ragas.llms import llm_factory
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    chosen_model = model or settings.groq_model
    output_path = out_path or run_path.with_name(f"{run_path.stem}_ragas.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load already-completed case IDs for seamless multi-day resume
    done_ids: set[str] = set()
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "scored":
                done_ids.add(row["id"])

    rows = [json.loads(l) for l in run_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Ragas reference metrics apply to answerable cases with valid response text
    todo = [
        r for r in rows
        if r.get("category") == "answerable"
        and r.get("schema_valid")
        and r.get("response")
        and not r["response"].get("refused")
        and r["id"] not in done_ids
    ]
    if limit is not None:
        todo = todo[:limit]

    print(f"[ragas] Model=groq/{chosen_model} | Already scored={len(done_ids)} | Todo={len(todo)}")
    if not todo:
        return output_path

    groq_client = AsyncOpenAI(
        api_key=settings.groq_api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    evaluator_llm = llm_factory(model=chosen_model, client=groq_client)
    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    for idx, rec in enumerate(todo, start=1):
        ds = Dataset.from_dict(
            {
                "user_input": [rec["question"]],
                "response": [rec["response"]["answer"]],
                "retrieved_contexts": [[c["text"] for c in rec.get("retrieved_chunks", [])]],
                "reference": [rec["expected_answer"]],
            }
        )
        print(f"[ragas] ({idx}/{len(todo)}) Scoring {rec['id']}...")
        try:
            res = evaluate(
                dataset=ds,
                metrics=metrics,
                llm=evaluator_llm,
                embeddings=embeddings,
                raise_exceptions=False,
            )
            df = res.to_pandas()
            row_out = {
                "id": rec["id"],
                "status": "scored",
                "faithfulness": _clean_score(df["faithfulness"].iloc[0]),
                "answer_relevancy": _clean_score(df["answer_relevancy"].iloc[0]),
                "context_precision": _clean_score(df["context_precision"].iloc[0]),
                "context_recall": _clean_score(df["context_recall"].iloc[0]),
                "model": f"groq/{chosen_model}",
            }
        except Exception as exc:
            msg = str(exc)
            row_out = {
                "id": rec["id"],
                "status": "not_scored",
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "context_recall": None,
                "error": f"{type(exc).__name__}: {msg}",
            }
            if "429" in msg or "rate_limit" in msg.lower():
                print(f"[ragas] Rate limit hit on {rec['id']}. Progress saved; resume later.")
                with output_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row_out) + "\n")
                break

        with output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row_out) + "\n")

        # Gentle pacing between cases for Groq free tier
        time.sleep(max(settings.groq_min_interval_seconds, 2.0))

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="Saved eval JSONL file")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()
    out = run_ragas_for_file(args.run, out_path=args.out, limit=args.limit, model=args.model)
    print(f"[ragas] Saved checkpoints to {out}")


if __name__ == "__main__":
    main()
