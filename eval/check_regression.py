"""Compare an evaluation summary against a saved baseline with justified tolerances.

Exit codes:
- 0: Passed within tolerances.
- 1: Real quality regression detected (metric dropped beyond tolerance).
- 2: `could_not_run` (API/quota/missing-secret error) — fails the CI job so it
     never shows a misleading green pass, while clearly labeling it as
     "COULD NOT RUN — not a quality regression".

Tolerance justification (see `docs/TOLERANCES.md`):
- Smoke suite (n=15): 1 case flip = 6.7%. Allowing 0.07 tolerance on refusal_correct
  and retrieval_hit_any tolerates a single run-to-run flip while failing on >=2 drops.
  schema_valid_rate and cited_ids_retrieved_rate have tolerance 0.0 (hard contracts).
- Full dev suite (n=70): 1 case flip = 1.4%. answer_accuracy tolerance 0.04 (~3 cases);
  hallucination_rate max increase +0.03; schema_valid_rate and cited_ids_retrieved_rate 0.0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SMOKE_TOLERANCES = {
    "schema_valid_rate": 0.0,
    "citation_present_rate": 0.0,
    "cited_ids_retrieved_rate": 0.0,
    "refusal_correct_rate": 0.07,
    "retrieval_hit_any_rate": 0.07,
}

FULL_TOLERANCES = {
    "schema_valid_rate": 0.0,
    "citation_present_rate": 0.0,
    "cited_ids_retrieved_rate": 0.0,
    "refusal_correct_rate": 0.04,
    "retrieval_hit_any_rate": 0.04,
    "answer_accuracy": 0.04,
    "hallucination_rate_max_increase": 0.03,
}


def _write_step_summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def check_regression(baseline: dict, candidate: dict, mode: str = "smoke") -> tuple[str, list[str]]:
    """Return (status, failures) where status is 'passed' | 'regressed' | 'could_not_run'."""
    if candidate.get("status") == "could_not_run":
        reason = candidate.get("reason", "unknown API/quota error")
        return "could_not_run", [f"Candidate run did not complete: {reason}"]

    tols = SMOKE_TOLERANCES if mode == "smoke" else FULL_TOLERANCES
    failures: list[str] = []

    b_det = baseline.get("deterministic", {})
    c_det = candidate.get("deterministic", {})
    for key in (
        "schema_valid_rate",
        "citation_present_rate",
        "cited_ids_retrieved_rate",
        "refusal_correct_rate",
        "retrieval_hit_any_rate",
    ):
        bv = b_det.get(key)
        cv = c_det.get(key)
        if bv is None or cv is None:
            continue
        tol = tols[key]
        if cv < bv - tol:
            failures.append(
                f"{key} regressed: baseline={bv:.4f}, candidate={cv:.4f}, delta={cv - bv:+.4f} (allowed >= -{tol:.4f})"
            )

    if mode == "full":
        bj = baseline.get("judge", {})
        cj = candidate.get("judge", {})
        if cj.get("scored_cases", 0) == 0:
            return "could_not_run", ["Judge returned 0 scored cases (API/quota failure)."]

        if bj.get("answer_accuracy") is not None and cj.get("answer_accuracy") is not None:
            bv, cv = bj["answer_accuracy"], cj["answer_accuracy"]
            tol = tols["answer_accuracy"]
            if cv < bv - tol:
                failures.append(
                    f"answer_accuracy regressed: baseline={bv:.4f}, candidate={cv:.4f}, delta={cv - bv:+.4f} (allowed >= -{tol:.4f})"
                )

        if bj.get("hallucination_rate") is not None and cj.get("hallucination_rate") is not None:
            bv, cv = bj["hallucination_rate"], cj["hallucination_rate"]
            tol = tols["hallucination_rate_max_increase"]
            if cv > bv + tol:
                failures.append(
                    f"hallucination_rate increased: baseline={bv:.4f}, candidate={cv:.4f}, delta={cv - bv:+.4f} (allowed <= +{tol:.4f})"
                )

    return ("regressed" if failures else "passed"), failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    status, messages = check_regression(baseline, candidate, mode=args.mode)

    if status == "could_not_run":
        msg = "; ".join(messages)
        print(f"::error::COULD NOT RUN (not a pass, not a quality regression): {msg}")
        _write_step_summary(
            f"### Regression Check: COULD NOT RUN (not a quality regression)\n\n"
            f"> Job failed intentionally so missing secrets or API/quota errors never show as a green pass.\n\n"
            f"> Reason: {msg}"
        )
        sys.exit(2)

    if status == "regressed":
        print("::error::Quality regression detected!")
        for m in messages:
            print(f"  - {m}")
        _write_step_summary(
            "### Regression Check: FAILED\n\n" + "\n".join(f"- {m}" for m in messages)
        )
        sys.exit(1)

    print(f"[regression] PASSED ({args.mode} mode): all checked metrics within tolerance.")
    _write_step_summary(f"### Regression Check: PASSED (`{args.mode}` mode)")


if __name__ == "__main__":
    main()
