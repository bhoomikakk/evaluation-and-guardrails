"""Human-vs-Judge agreement audit (30 cases).

Usage:
  # Generate the 30-case labeling sheet from a saved dev run:
  python -m eval.agreement create --run results/baseline_dev.jsonl

  # Compute agreement & disagreements after filling in human labels:
  python -m eval.agreement report --labels data/review/judge_labels.jsonl --run results/baseline_dev.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from config.settings import PROJECT_ROOT

REVIEW_MD = PROJECT_ROOT / "data" / "review" / "judge_agreement_sheet.md"
LABELS_JSONL = PROJECT_ROOT / "data" / "review" / "judge_labels.jsonl"
REPORT_JSON = PROJECT_ROOT / "results" / "judge_agreement_report.json"


def compute_agreement(pairs: list[tuple[bool, bool]]) -> dict:
    """Compute exact agreement, confusion counts, and Cohen's kappa."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": None, "cohens_kappa": None}

    tp = sum(1 for h, j in pairs if h and j)
    tn = sum(1 for h, j in pairs if not h and not j)
    fp = sum(1 for h, j in pairs if not h and j)  # judge passed, human failed
    fn = sum(1 for h, j in pairs if h and not j)  # judge failed, human passed

    p_o = (tp + tn) / n
    p_h_pos = (tp + fn) / n
    p_j_pos = (tp + fp) / n
    p_e = (p_h_pos * p_j_pos) + ((1 - p_h_pos) * (1 - p_j_pos))
    kappa = (p_o - p_e) / (1 - p_e) if (1 - p_e) > 0 else 1.0

    return {
        "n": n,
        "exact_matches": tp + tn,
        "agreement": round(p_o, 4),
        "cohens_kappa": round(kappa, 4),
        "confusion": {
            "human_pass_judge_pass": tp,
            "human_fail_judge_fail": tn,
            "human_fail_judge_pass_lenient_judge": fp,
            "human_pass_judge_fail_strict_judge": fn,
        },
    }


def create_sheet(run_path: Path, sample_size: int = 30, seed: int = 42) -> None:
    rows = [json.loads(l) for l in run_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Prefer balanced sample across categories; only include cases with judge output
    scored = [r for r in rows if r.get("judge", {}).get("status") == "scored"]
    pool = scored if len(scored) >= sample_size else rows

    rng = random.Random(seed)
    by_cat: dict[str, list[dict]] = {}
    for r in pool:
        by_cat.setdefault(r["category"], []).append(r)

    chosen: list[dict] = []
    # Draw proportionally across categories (aiming for ~18 answerable, 6 unanswerable, 6 off_topic)
    quotas = {"answerable": 18, "unanswerable": 6, "off_topic_or_injection": 6}
    for cat, q in quotas.items():
        items = list(by_cat.get(cat, []))
        rng.shuffle(items)
        chosen.extend(items[:q])

    # Top up if any category had fewer scored rows
    chosen_ids = {r["id"] for r in chosen}
    remaining = [r for r in pool if r["id"] not in chosen_ids]
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, sample_size - len(chosen))])
    chosen.sort(key=lambda r: r["id"])

    LABELS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with LABELS_JSONL.open("w", encoding="utf-8") as f:
        for r in chosen:
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "category": r["category"],
                        "human_correct": None,
                        "human_supported": None,
                        "notes": "",
                    }
                )
                + "\n"
            )

    # IMPORTANT: Hide the judge's verdict in the labeling sheet so human labeling is unbiased!
    md_lines = [
        "# Judge Agreement Audit — 30 Answers to Label by Hand",
        "",
        "Label each answer **before** looking at the judge verdict (hidden on purpose to avoid bias!).",
        "Record `true`/`false` in `data/review/judge_labels.jsonl` for:",
        "- `human_correct`: Was the answer factually accurate (or a proper refusal when refusal was expected)?",
        "- `human_supported`: If the bot answered (did not refuse), is **every** claim supported by the retrieved chunks? (`null` if refused.)",
        "",
        "When done, run:",
        "```powershell",
        f".venv\\Scripts\\python.exe -m eval.agreement report --labels data/review/judge_labels.jsonl --run {run_path.as_posix()}",
        "```",
        "",
    ]
    for r in chosen:
        resp = r.get("response") or {}
        md_lines.extend(
            [
                "---",
                "",
                f"### {r['id']} | `{r['category']}` (`{r['subtype']}`)",
                f"**Question:** {r['question']}",
                f"**Expected answer / rule:** {r['expected_answer']}",
                f"**Bot `refused`:** `{resp.get('refused')}` | **Citations:** `{resp.get('citations')}` | **Schema valid:** `{r.get('schema_valid')}`",
                f"**Bot `answer`:** {resp.get('answer', r.get('raw_output', ''))}",
                "",
                "**Retrieved chunks (abbreviated):**",
            ]
        )
        for ch in r.get("retrieved_chunks", []):
            snippet = ch["text"].replace("\n", " ")[:320]
            md_lines.append(f"- **[{ch['chunk_id']}]** (score={ch['score']}): {snippet}...")
        md_lines.extend(
            [
                "",
                "- [ ] `human_correct`: `true` / `false`   |   `human_supported`: `true` / `false` / `null`",
                "- Notes:",
                "",
            ]
        )

    REVIEW_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[agreement] Wrote {len(chosen)} blind cases to {REVIEW_MD} and {LABELS_JSONL}")


def report_agreement(labels_path: Path, run_path: Path) -> None:
    labels = {
        r["id"]: r
        for r in (json.loads(l) for l in labels_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    runs = {
        r["id"]: r
        for r in (json.loads(l) for l in run_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    correct_pairs: list[tuple[bool, bool]] = []
    supported_pairs: list[tuple[bool, bool]] = []
    disagreements: list[dict] = []

    for cid, lbl in sorted(labels.items()):
        rec = runs.get(cid)
        if not rec:
            continue
        judge = rec.get("judge", {})
        if judge.get("status") != "scored":
            continue

        hc = lbl.get("human_correct")
        jc = judge.get("correct")
        if isinstance(hc, bool) and isinstance(jc, bool):
            correct_pairs.append((hc, jc))
            if hc != jc:
                disagreements.append(
                    {
                        "id": cid,
                        "metric": "correct",
                        "human": hc,
                        "judge": jc,
                        "human_notes": lbl.get("notes", ""),
                        "judge_reason": judge.get("correct_reason", ""),
                        "question": rec["question"],
                    }
                )

        hs = lbl.get("human_supported")
        js = judge.get("supported")
        if isinstance(hs, bool) and isinstance(js, bool):
            supported_pairs.append((hs, js))
            if hs != js:
                disagreements.append(
                    {
                        "id": cid,
                        "metric": "supported",
                        "human": hs,
                        "judge": js,
                        "human_notes": lbl.get("notes", ""),
                        "judge_reason": judge.get("supported_reason", ""),
                        "unsupported_claims": judge.get("unsupported_claims", []),
                        "question": rec["question"],
                    }
                )

    report = {
        "run_file": str(run_path),
        "labels_file": str(labels_path),
        "correctness": compute_agreement(correct_pairs),
        "supportedness": compute_agreement(supported_pairs),
        "disagreements": disagreements,
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_create = sub.add_parser("create")
    p_create.add_argument("--run", type=Path, required=True)
    p_create.add_argument("--sample-size", type=int, default=30)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--labels", type=Path, default=LABELS_JSONL)
    p_rep.add_argument("--run", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "create":
        create_sheet(args.run, sample_size=args.sample_size)
    else:
        report_agreement(args.labels, args.run)


if __name__ == "__main__":
    main()
