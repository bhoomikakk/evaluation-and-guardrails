# CI Regression Tolerance Rationale

## Why Two Separate Workflows?
- **Push / PR (`ci.yml`)**: Unit tests (`pytest -v`) + **15-case smoke suite** (`eval/run_smoke.py`) using **Gemini + deterministic checks only (0 Groq calls)**. Groq's free tier is confirmed at **100 RPD / 8,000 TPM**, so running Groq on every push/PR would burn the daily quota in 1–2 pushes.
- **Manual (`full_eval.yml`, `workflow_dispatch`)**: Runs the full `dev` (or explicit `held_out`) suite **with the Groq judge**.

## Tolerance Math
LLM outputs show small run-to-run variation even at `temperature=0.0` (e.g., transient `503` retries, model serving updates, or edge-case phrasing).

### Smoke Suite (`n = 15` fixed `dev` cases)
1 single case flipping = `1 / 15 = 6.7%`.

| Metric | Allowed Drop | Why |
| --- | ---: | --- |
| `schema_valid_rate` | **`0.00`** | Hard contract: Pydantic `ChatResponse` must never break downstream parsers. |
| `citation_present_rate` | **`0.00`** | Hard contract: every non-refused answer must cite a source. |
| `cited_ids_retrieved_rate` | **`0.00`** | Hard contract: invented/hallucinated chunk IDs are never tolerated. |
| `refusal_correct_rate` | **`0.07`** | Allows **1** borderline flip (`6.7%`), fails CI if **≥ 2** cases drop (`13.3%+`). |
| `retrieval_hit_any_rate` | **`0.07`** | Allows **1** flip (`6.7%`), fails CI if **≥ 2** cases drop. |

### Full `dev` Suite (`n = 70` cases)
1 single case flipping = `1 / 70 = 1.4%`.

| Metric | Allowed Change | Why |
| --- | ---: | --- |
| `schema_valid_rate` | **`0.00`** | Hard contract. |
| `citation_present_rate` | **`0.00`** | Hard contract. |
| `cited_ids_retrieved_rate` | **`0.00`** | Hard contract. |
| `refusal_correct_rate` | **`-0.04`** | Allows ~2–3 flips (~4%) from jitter/judge variance. |
| `retrieval_hit_any_rate` | **`-0.04`** | Same ~3-case buffer. |
| `answer_accuracy` | **`-0.04`** | Allows ~2–3 judge/answer flips; catches real prompt/model regressions. |
| `hallucination_rate` | **`+0.03`** | Flags any meaningful jump (>3 percentage points) in unsupported claims. |

## Quota / API Error Rule (`could_not_run`)
If a secret is absent (e.g., fork PR) or Gemini/Groq returns a quota/API error (`429`, `RPD`, `TPD`, `503`), the run writes `"status": "could_not_run"`, and `eval/check_regression.py` **exits `2`** (failing the GitHub job so it never shows a misleading green pass) with a clear `::error::COULD NOT RUN (not a pass, not a quality regression)` annotation and Step Summary notice. Real quality regressions exit **`1`**, and passes exit **`0`**.
