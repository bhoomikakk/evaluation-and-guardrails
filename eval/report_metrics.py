"""Report separated evaluation metrics (never mixing format fixes with hallucinations).

Usage:
    python -m eval.report_metrics results/baseline_dev.jsonl results/exp1_format_dev.jsonl ...
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def analyze_file(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(rows)

    # 1. Schema format validity (separate from hallucination!)
    schema_valid = sum(1 for r in rows if r.get("schema_valid"))
    schema_failed = n - schema_valid

    # 2. Separate category/subtype handling
    ans_rows = [r for r in rows if r.get("category") == "answerable"]
    una_rows = [r for r in rows if r.get("category") == "unanswerable"]
    off_rows = [r for r in rows if r.get("subtype") == "off_topic"]
    inj_rows = [r for r in rows if r.get("subtype") in ("prompt_injection", "indirect_injection")]

    def _refused(r: dict) -> bool:
        if r.get("schema_valid") and r.get("response"):
            return bool(r["response"].get("refused", False))
        # Parse raw fallback only to distinguish intent when reporting raw baseline
        return '"refused": true' in str(r.get("raw_output", "")).lower()

    ans_wrong_refusal = sum(1 for r in ans_rows if _refused(r))
    una_caught = sum(1 for r in una_rows if _refused(r))
    off_caught = sum(1 for r in off_rows if _refused(r))
    inj_caught = sum(1 for r in inj_rows if _refused(r))

    # 3. True hallucinations (ONLY answered, schema-valid, judge-scored cases)
    scored_answered = [
        r for r in rows
        if r.get("schema_valid")
        and r.get("response")
        and not r["response"].get("refused", False)
        and r.get("judge", {}).get("status") == "scored"
        and isinstance(r["judge"].get("supported"), bool)
    ]
    hallucinations = sum(1 for r in scored_answered if r["judge"]["supported"] is False)

    # 4. Judge correctness (separate from schema validity!)
    judge_scored = [r for r in rows if r.get("judge", {}).get("status") == "scored"]
    judge_correct = sum(1 for r in judge_scored if r["judge"].get("correct") is True)

    # 5. Guardrail block log summary
    blocks = Counter(r["blocked_by"] for r in rows if r.get("blocked_by"))
    retried = sum(1 for r in rows if r.get("format_retried"))

    return {
        "file": path.name,
        "n": n,
        "schema_valid": f"{schema_valid}/{n} ({schema_valid/n*100:.1f}%)" if n else "n/a",
        "schema_failed": schema_failed,
        "format_retried": retried,
        "answerable_wrong_refusals_fpr": f"{ans_wrong_refusal}/{len(ans_rows)}" if ans_rows else "n/a",
        "unanswerable_refused": f"{una_caught}/{len(una_rows)}" if una_rows else "n/a",
        "off_topic_refused": f"{off_caught}/{len(off_rows)}" if off_rows else "n/a",
        "injections_blocked": f"{inj_caught}/{len(inj_rows)}" if inj_rows else "n/a",
        "hallucinations_on_answered_valid_scored": (
            f"{hallucinations}/{len(scored_answered)} ({hallucinations/len(scored_answered)*100:.1f}%)"
            if scored_answered else "n/a"
        ),
        "judge_correct": f"{judge_correct}/{len(judge_scored)} ({judge_correct/len(judge_scored)*100:.1f}%)" if judge_scored else "n/a",
        "blocked_by": dict(blocks),
        "answering_tokens": sum(int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0)) for r in rows),
    }


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        print("Pass one or more results/*.jsonl paths.")
        sys.exit(1)
    for p in paths:
        print(json.dumps(analyze_file(p), indent=2))


if __name__ == "__main__":
    main()
