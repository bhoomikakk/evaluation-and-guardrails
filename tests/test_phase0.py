"""Unit tests for Phase 0 components (no API keys required)."""

from pathlib import Path

from config.settings import settings
from src.ingest import build_chunks, parse_rst_sections
from src.llm import LLMCache
from src.rag import parse_chat_response
from src.schemas import ChatResponse, LLMResult


def test_guardrails_default_off():
    assert settings.guardrails_enabled is False


def test_chat_response_schema_valid():
    raw = (
        '{"answer": "StandardScaler removes the mean and scales to unit variance.", '
        '"citations": ["preprocessing_0001"], "refused": false, "refusal_reason": null}'
    )
    parsed, err = parse_chat_response(raw)
    assert err is None
    assert isinstance(parsed, ChatResponse)
    assert parsed.citations == ["preprocessing_0001"]
    assert parsed.refused is False


def test_chat_response_schema_invalid_detected():
    parsed, err = parse_chat_response('{"answer": "missing required fields"}')
    assert parsed is None
    assert err is not None


def test_chat_response_strips_json_fences():
    raw = '```json\n{"answer": "ok", "citations": [], "refused": true, "refusal_reason": "not in docs"}\n```'
    parsed, err = parse_chat_response(raw)
    assert err is None
    assert parsed is not None
    assert parsed.refused is True


def test_rst_section_parser_extracts_titles():
    sample = (
        "Main Title\n"
        "==========\n\n"
        "Intro paragraph with enough text to be kept.\n\n"
        "Standardization\n"
        "---------------\n\n"
        "StandardScaler standardizes features by removing the mean.\n"
    )
    sections = parse_rst_sections(sample)
    titles = [t for t, _ in sections]
    assert "Main Title" in titles
    assert "Standardization" in titles


def test_build_chunks_stable_unique_ids():
    first = build_chunks()
    second = build_chunks()
    ids_1 = [c.chunk_id for c in first]
    ids_2 = [c.chunk_id for c in second]
    assert len(ids_1) > 20
    assert ids_1 == ids_2
    assert len(ids_1) == len(set(ids_1))


def test_chunks_do_not_start_or_end_mid_word():
    """Verify every chunk body aligns cleanly to word/line boundaries in source docs."""
    import re
    from src.ingest import DOC_FILES, _split_paragraphs, parse_rst_sections

    def norm(s: str) -> str:
        s = "\n".join(line.strip() for line in s.splitlines())
        return re.sub(r"\n{2,}", "\n\n", s).strip()

    raw_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    bad_starts: list[str] = []
    bad_ends: list[str] = []

    for fname in DOC_FILES:
        raw_text = (raw_dir / fname).read_text(encoding="utf-8")
        for title, body in parse_rst_sections(raw_text):
            if len(body) < 80:
                continue
            norm_body = norm(body)
            for piece in _split_paragraphs(body, chunk_size=1200, overlap=200):
                if len(piece) < 60:
                    continue
                norm_piece = norm(piece)
                pos = norm_body.find(norm_piece)
                assert pos != -1, f"Chunk not found in section {title} of {fname}: {norm_piece[:80]!r}"
                if pos > 0 and norm_body[pos - 1].isalnum() and norm_piece[0].isalnum():
                    bad_starts.append(f"{fname}/{title}: ...{norm_body[max(0, pos-10):pos+25]!r}")
                end = pos + len(norm_piece)
                if end < len(norm_body) and norm_body[end].isalnum() and norm_piece[-1].isalnum():
                    bad_ends.append(f"{fname}/{title}: ...{norm_body[max(0, end-25):end+10]!r}")

    assert not bad_starts, f"Mid-word chunk starts found: {bad_starts[:5]}"
    assert not bad_ends, f"Mid-word chunk ends found: {bad_ends[:5]}"


def test_code_blocks_stay_intact_when_small():
    from src.ingest import _split_paragraphs

    sample = (
        "Intro paragraph explaining scaling in machine learning workflows cleanly.\n\n"
        "Example::\n\n"
        "    from sklearn.preprocessing import StandardScaler\n"
        "    scaler = StandardScaler()\n"
        "    X_scaled = scaler.fit_transform(X_train)\n\n"
        + ("Another prose paragraph about cross validation. " * 25)
    )
    chunks = _split_paragraphs(sample, chunk_size=500, overlap=120)
    code_hits = [c for c in chunks if "from sklearn.preprocessing import StandardScaler" in c]
    assert code_hits, "Code block missing from chunks"
    assert all("X_scaled = scaler.fit_transform(X_train)" in c for c in code_hits)


def test_llm_cache_round_trip(tmp_path: Path):
    cache = LLMCache(db_path=tmp_path / "cache.sqlite")
    key = cache.make_key("gemini", "gemini-3.5-flash-lite", "sys", "usr", 0.0, True)
    assert cache.get(key) is None
    cache.set(
        key,
        LLMResult(
            text='{"answer":"hi","citations":[],"refused":false,"refusal_reason":null}',
            provider="gemini",
            model="gemini-3.5-flash-lite",
            prompt_tokens=10,
            completion_tokens=20,
            latency_ms=100.0,
        ),
    )
    hit = cache.get(key)
    assert hit is not None
    assert hit.cached is True
    assert hit.prompt_tokens == 10
    assert hit.completion_tokens == 20
