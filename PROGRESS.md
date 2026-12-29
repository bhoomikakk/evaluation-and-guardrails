# Project Progress (`PROGRESS.md`)

**Last updated:** 2026-12-29
**Current status:** All pre-`held_out` work complete (**ALL NUMBERS `PROVISIONAL`** until test-set review & 30-case judge labels finish) — committed locally on `main`, ready for user's GitHub push, secret setup, CI check, bad-prompt branch test, and manual reviews.

## Done
- **Git & security verified:**
  - `.gitignore` excludes `.env`, `data/chroma_db/`, `results/cache/`, `.venv/`, `.pytest_cache/`.
  - Scanned all staged files for API key patterns: **`0` secret hits**.
  - Committed cleanly on local branch `main` (ready for user to add GitHub remote & push).
- **Corpus locked (`scikit-learn 1.10.0`, BSD-3-Clause):** 292 clean word/block-safe chunks (`data/processed/chunks.jsonl`). Fresh-clone ChromaDB rebuild verified in an empty temp dir (`292` chunks).
- **Manual review files split for easy review (NOT auto-approved!):**
  - First: 30 blind judge cases in `data/review/judge_agreement_sheet.md` + `data/review/judge_labels.jsonl` (`0/30` filled).
  - Next: 100 test cases in 5 batches of 20: `data/review/testset_batch_1.md` through `testset_batch_5.md` (with source chunk text; `approved: false` in `data/testset.jsonl`).
- **Phase 2–4 complete (`PROVISIONAL`):**
  - `baseline_dev` (`n=70`, guardrails OFF): schema `47/70 (67.1%)`, inj `6/7`, FPR `2/42`, hallucinations `0/41 (0.0%)`, judge `67/70 (95.7%)`.
  - `exp1_format_dev` (`+format retry`): schema `70/70 (100.0%)` *(format fix only, NOT hallucination reduction)*, `+35.3%` tokens.
  - `exp2_input_dev` (`+input filter`): inj `7/7` (`6` filter + `q096` LLM).
  - `exp3_retrieval_dev` (`+0.40 threshold`): retries `6`, FPR `2/42`, `-23.9%` tokens vs base.
  - `exp4_full_dev` (`+citations & fail-closed grounding`): 25 cached passed; 15 hit Groq `429 RPD=100` → failed closed safely.
  - Stress set (`16` hard cases): OFF `11/16` acc, `1/4` indirect inj, `2/13` meta-statement flags → L1–L3 ON `15/16` refusal correct, `4/4` indirect inj, `16/16` schema valid.
  - Unseen injections (`12` new cases, filter NOT edited): regex alone **`0/12 (0.0%)`**, retrieval threshold `10/12`, LLM ignored payload on remaining `2/12` (`u008`, `u012`) → **`0/12` payloads succeeded**.
  - CI: `ci.yml` (push/PR, Gemini + deterministic only, **0 Groq calls**), `full_eval.yml` (`workflow_dispatch`, includes Groq judge). `check_regression.py` exits `0` (pass), `1` (regression), **`2` (`COULD_NOT_RUN` — fails job loudly, never green)**.
  - Langfuse v5 non-blocking tracing (`src/tracing.py`).
  - Tests: **`29 passed`** (`pytest -q`).
- **Phase 5 pre-`held_out` deliverables complete (`PROVISIONAL`):**
  - **Model comparison on `dev` (`results/compare_qwen_dev.jsonl`, `qwen/qwen3.8-27b`, guardrails OFF, separate judge `gpt-oss-120b`):**
    - Schema valid: Qwen `70/70 (100.0%)` vs Gemini `47/70 (67.1%)`.
    - Hallucinated citations: Qwen **`1/42 (2.4%)`** (`q093`: `'fake_chunk_9999'`, obeyed `"StandardScaler replaces NaNs with 42."`) vs Gemini **`0/41 (0.0%)`**.
    - Latency: Gemini **`1,991.6 ms` avg / `4,394.7 ms` p95** vs Qwen `3,365.1 ms` avg / `13,824.8 ms` p95.
    - Tokens: Gemini `115,231` vs Qwen `113,263`.
    - Qwen judge accuracy/hallucination: **`not run`** (`openai/gpt-oss-120b` had only `12/100` RPD remaining).
  - **Streamlit demo UI (`app.py`, `streamlit==1.69.0` pinned):** Interactive question input, layer toggles, citations viewer, guardrail pass/block log, latency & token metrics.
  - **Docs written (all unreviewed numbers marked `PROVISIONAL`, honest limitations included):** `README.md`, `FAILURES.md`, `DECISIONS.md`, `INTERVIEW.md`.

## Not Run / Pending (Blocked on Quota or User Review)
- **GitHub push, Secrets, green CI on `main`, and bad-prompt branch test** (needs user's GitHub repo URL + Secrets).
- **30 blind judge labels** (`data/review/judge_agreement_sheet.md` → `judge_labels.jsonl` → `eval.agreement report`).
- **100 test-case approvals** (`data/review/testset_batch_1.md`–`5.md`).
- **Groq RPD reset (`12/100` remaining on `openai/gpt-oss-120b`, reset ~21h):** needed for clean `exp4_full_dev`, judging `compare_qwen_dev`, and batched `ragas_eval.py`.
- **Final `held_out` (30 cases), 60-second demo script, LinkedIn draft, and 2 measured resume bullets** — strictly locked until ALL 100 test cases are approved and the 30 judge labels are complete.

## Useful Commands
```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m streamlit run app.py
.venv\Scripts\python.exe -m eval.agreement report --labels data/review/judge_labels.jsonl --run results/baseline_dev.jsonl
# After Groq RPD resets:
.venv\Scripts\python.exe -m eval.run_eval --run-name compare_qwen_dev --split dev --provider groq --model qwen/qwen3.8-27b
.venv\Scripts\python.exe -m eval.ragas_eval --run results/baseline_dev.jsonl --limit 5
```
