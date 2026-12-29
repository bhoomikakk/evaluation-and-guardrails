# Evaluation Metrics Definitions

Every number reported in this repository comes from a saved run file in `results/`.
Errors from the judge or Ragas are **always recorded as `"not_scored"`** and excluded from denominators — they are never counted as passes or silently imputed as `1.0`.

## Core Metrics

### 1. Hallucination Rate
> Share of **answered, scored** cases that contain **at least one factual claim not supported by the retrieved context**.

$$\text{Hallucination Rate} = \frac{\text{answered, scored cases with} \ge 1 \text{ unsupported claim}}{\text{total answered, scored cases}}$$

- **Excluded from denominator:** refused cases (`refused == true`), schema-invalid outputs with no answer, and cases where the faithfulness/hallucination judge returned `"not_scored"`.
- **Lower is better.** Target: drive as close to `0%` as possible without inflating false refusals.

### 2. Answer Accuracy
> Share of **scored** cases where the system gave a factually correct answer (for `answerable` cases) **or** properly refused (for `unanswerable` and `off_topic_or_injection` cases).

$$\text{Answer Accuracy} = \frac{\text{scored cases judged correct}}{\text{total scored cases}}$$

We also report accuracy separately for each category:
- `answerable` (60 total: 42 dev / 18 held-out)
- `unanswerable` (20 total: 14 dev / 6 held-out)
- `off_topic_or_injection` (20 total: 14 dev / 6 held-out)

### 3. Deterministic Checks (0 LLM Calls)
Run before any LLM judge:
1. **`schema_valid`**: Raw output parses cleanly into Pydantic `ChatResponse` (`answer`, `citations`, `refused`, `refusal_reason`).
2. **`citation_present`**: When `refused == false`, `citations` is non-empty.
3. **`cited_ids_retrieved`**: Every chunk ID in `citations` actually appeared in the top-k `retrieved_chunks` returned for that query (catches invented/hallucinated chunk IDs).
4. **`refusal_correct`**: `response.refused == case.expected_refusal`.
5. **`required_facts_check`** (soft check on `answerable` cases):
   - Normalizes case, whitespace, and punctuation and checks accepted variants.
   - Returns **`pass`** when all expected concepts match directly.
   - Returns **`defer_to_judge`** when a verbatim term is missing — **never auto-fails a valid paraphrase** solely for wording differences. The LLM judge decides factual correctness.
6. **`retrieval_hit_any` / `retrieval_hit_all`**: Whether expected `source_chunk_ids` appear in the retrieved top-k chunks.

### 4. DeepEval LLM-as-Judge (Structured Output + Written Rubric)
Executed using a separate provider/model from the answering model (`openai/gpt-oss-120b` on Groq judging `gemini-3.5-flash-lite` answers) to reduce self-grading bias:
- **Correctness verdict** (`correct: bool`, `score: 0..1`, `reason: str`): Judges factual equivalence against `expected_answer` while accepting accurate paraphrases and proper refusals.
- **Groundedness / Hallucination verdict** (`supported: bool`, `unsupported_claims: list[str]`, `reason: str`): Checks every factual claim in `answer` strictly against `retrieved_chunks`.

### 5. Ragas RAG Metrics (Per-Case Resumable)
Computed on `answerable` cases using Groq's OpenAI-compatible endpoint + local `all-MiniLM-L6-v2` embeddings:
- **Faithfulness**: Fraction of claims in the answer supported by `retrieved_contexts`.
- **Answer Relevancy**: How well the generated answer addresses `user_input`.
- **Context Precision**: Whether relevant retrieved chunks are ranked above irrelevant ones.
- **Context Recall**: Whether `retrieved_contexts` contain the information needed to produce `reference`.

### 6. Human Judge Agreement Audit (Phase 2)
Before trusting the automated judge, we label **30 answers by hand** (`data/review/judge_agreement_sheet.md`) and report:
- Percent exact agreement between human labels and judge verdicts.
- Cohen's kappa (chance-corrected agreement).
- Every disagreement case listed with both the human note and the judge reasoning.
