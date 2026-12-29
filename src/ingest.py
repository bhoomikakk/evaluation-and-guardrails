"""Document ingestion: parse scikit-learn .rst files -> stable chunks -> ChromaDB.

Run with:
    python -m src.ingest
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from config.settings import settings
from src.schemas import ChunkRecord

# reStructuredText section underline characters in scikit-learn docs
_UNDERLINE_CHARS = set("=-~^`#*+")

# Order of docs we ingest (explicit list so chunking is deterministic)
DOC_FILES = [
    "preprocessing.rst",
    "compose.rst",
    "cross_validation.rst",
    "model_evaluation.rst",
]


def _is_underline(line: str, prev_line: str) -> bool:
    stripped = line.strip()
    if len(stripped) < 3:
        return False
    if len(set(stripped)) != 1 or stripped[0] not in _UNDERLINE_CHARS:
        return False
    return bool(prev_line.strip()) and len(stripped) >= min(len(prev_line.strip()), 3)


def _clean_rst_line(line: str) -> str:
    """Lightly clean Sphinx/reST markup while preserving technical facts."""
    # Convert :role:`text <target>` -> text, :role:`target` -> target
    line = re.sub(r":[a-zA-Z_]+:`([^`<]+?)\s*<[^>]+>`", r"\1", line)
    line = re.sub(r":[a-zA-Z_]+:`~?([^`]+)`", r"\1", line)
    # Remove literal double backticks around identifiers
    line = line.replace("``", "`")
    # Remove Sphinx reference anchors like .. _standardization:
    if re.match(r"^\.\.\s+_[\w-]+:\s*$", line.strip()):
        return ""
    return line


def parse_rst_sections(text: str) -> list[tuple[str, str]]:
    """Split an .rst file into (section_title, section_body) tuples."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = "Introduction"
    current_lines: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        # Detect title followed by underline (e.g., "Standardization\n---------------")
        if i + 1 < len(lines) and _is_underline(lines[i + 1], line):
            # Ignore pure overline/underline wrappers on top-level title
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_title, body))
                current_lines = []
            current_title = _clean_rst_line(line).strip()
            i += 2
            continue

        # Skip pure overline lines for main document heading
        stripped = line.strip()
        if (
            len(stripped) >= 3
            and len(set(stripped)) == 1
            and stripped[0] in _UNDERLINE_CHARS
            and i + 2 < len(lines)
            and _is_underline(lines[i + 2], lines[i + 1])
        ):
            i += 1
            continue

        cleaned = _clean_rst_line(line)
        # Drop noisy visual-only Sphinx directives
        if re.match(r"^\.\.\s+(currentmodule|module|image|figure|only|rubric|raw|toctree)::", cleaned.strip()):
            i += 1
            # Skip indented directive option lines
            while i < len(lines) and (lines[i].startswith("   ") or lines[i].startswith("\t") or not lines[i].strip()):
                if not lines[i].strip():
                    break
                i += 1
            continue

        current_lines.append(cleaned)
        i += 1

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_title, body))

    return sections


def _is_code_block(block: str) -> bool:
    """Return True for doctest, Sphinx code-block, literal-intro, or indented blocks."""
    lines = [ln for ln in block.splitlines() if ln.strip()]
    if not lines:
        return False
    first = lines[0].lstrip()
    if first.startswith((">>>", ".. code-block::", ".. code::", ".. prompt::")):
        return True
    # Indented code / literal blocks (at least 2 spaces on every non-empty line)
    if all(ln.startswith(("  ", "\t")) for ln in lines):
        return True
    # Prose intro ending in "::" glued to an indented or doctest block
    if any(ln.lstrip().startswith(">>>") for ln in lines):
        return True
    # reST tables (borders like "=== ===" or "+---+---+" or multi-column aligned spaces)
    return any(re.match(r"^\s*([=+-]{3,}(\s+[=+-]{3,})+|\+[-=]+)", ln) for ln in lines)


def _split_into_blocks(text: str) -> list[str]:
    """Split section text into atomic prose paragraphs and complete code blocks."""
    lines = text.splitlines()
    blocks: list[str] = []
    i = 0

    while i < len(lines):
        # Skip leading blank lines
        if not lines[i].strip():
            i += 1
            continue

        stripped = lines[i].strip()

        # Sphinx code directives: keep header + all indented lines (even across blank lines)
        if re.match(r"^\.\.\s+(code-block|code|prompt)::", stripped):
            buf = [lines[i]]
            i += 1
            while i < len(lines):
                if not lines[i].strip():
                    # Look ahead: stay in block if next non-empty line is still indented
                    j = i
                    while j < len(lines) and not lines[j].strip():
                        j += 1
                    if j < len(lines) and lines[j].startswith((" ", "\t")):
                        buf.extend(lines[i:j])
                        i = j
                        continue
                    break
                if lines[i].startswith((" ", "\t")):
                    buf.append(lines[i])
                    i += 1
                else:
                    break
            blocks.append("\n".join(buf).strip("\n"))
            continue

        # Collect a normal paragraph or doctest block
        buf = [lines[i]]
        i += 1
        while i < len(lines) and lines[i].strip():
            buf.append(lines[i])
            i += 1

        # If paragraph introduces a literal block with '::', glue the following indented block
        block_text = "\n".join(buf).rstrip()
        if block_text.endswith("::"):
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].startswith(("  ", "\t", ">>>")):
                code_lines: list[str] = []
                k = j
                while k < len(lines):
                    if not lines[k].strip():
                        m = k
                        while m < len(lines) and not lines[m].strip():
                            m += 1
                        if m < len(lines) and lines[m].startswith(("  ", "\t", ">>>")):
                            code_lines.extend(lines[k:m])
                            k = m
                            continue
                        break
                    if lines[k].startswith(("  ", "\t", ">>>", "...")):
                        code_lines.append(lines[k])
                        k += 1
                    else:
                        break
                if code_lines:
                    combined = block_text + "\n\n" + "\n".join(code_lines).rstrip()
                    blocks.append(combined)
                    i = k
                    continue

        blocks.append(block_text)

    return [b for b in blocks if b.strip()]


def _split_long_line_on_words(line: str, max_chars: int) -> list[str]:
    """Split a single very long line strictly on word boundaries."""
    words = line.split()
    if not words:
        return []
    pieces: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for word in words:
        add = len(word) + (1 if cur else 0)
        if cur and cur_len + add > max_chars:
            pieces.append(" ".join(cur))
            cur = [word]
            cur_len = len(word)
        else:
            cur.append(word)
            cur_len += add
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _split_long_block(block: str, max_chars: int) -> list[str]:
    """Split an oversized block strictly on line boundaries (or word boundaries)."""
    lines = block.splitlines()
    pieces: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for line in lines:
        if len(line) > max_chars:
            if cur:
                pieces.append("\n".join(cur).strip("\n"))
                cur = []
                cur_len = 0
            pieces.extend(_split_long_line_on_words(line, max_chars))
            continue

        add = len(line) + (1 if cur else 0)
        if cur and cur_len + add > max_chars:
            pieces.append("\n".join(cur).strip("\n"))
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += add

    if cur:
        pieces.append("\n".join(cur).strip("\n"))
    return [p for p in pieces if p.strip()]


def _word_safe_tail(text: str, target_chars: int) -> str:
    """Return the trailing ~target_chars of prose text, starting on a whole word."""
    if target_chars <= 0 or len(text) <= target_chars:
        return ""
    cut = len(text) - target_chars
    # Advance forward to the next whitespace boundary so we never start mid-word
    match = re.search(r"\s+", text[cut:])
    if not match:
        return ""
    return text[cut + match.end() :].strip()


def _select_overlap_blocks(prev_blocks: list[str], overlap: int) -> list[str]:
    """Carry over whole trailing blocks for overlap (no partial slices)."""
    if overlap <= 0 or not prev_blocks:
        return []

    last = prev_blocks[-1]
    # Never overlap a large code/table block; allow a small one if <= 2x overlap
    if _is_code_block(last):
        return [last] if len(last) <= overlap * 2 else []

    chosen: list[str] = []
    total = 0
    for block in reversed(prev_blocks):
        if _is_code_block(block):
            break
        add = len(block) + (2 if chosen else 0)
        if total + add <= overlap * 2:
            chosen.append(block)
            total += add
        else:
            break

    chosen.reverse()
    return chosen


def _split_paragraphs(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Pack atomic blocks into chunks with word/line-safe boundaries and overlap."""
    raw_blocks = _split_into_blocks(text)
    # Allow code blocks up to 1.4x chunk_size so examples stay intact in one chunk
    max_code_block = int(chunk_size * 1.4)

    blocks: list[str] = []
    block_from_split: list[bool] = []
    for block in raw_blocks:
        limit = max_code_block if _is_code_block(block) else chunk_size
        if len(block) > limit:
            pieces = _split_long_block(block, chunk_size)
            blocks.extend(pieces)
            block_from_split.extend([True] * len(pieces))
        else:
            blocks.append(block)
            block_from_split.append(False)

    chunks: list[str] = []
    current: list[str] = []
    current_split: list[bool] = []
    current_len = 0

    for block, is_split in zip(blocks, block_from_split):
        added_len = len(block) + (2 if current else 0)
        limit = max_code_block if (_is_code_block(block) and not current) else chunk_size
        if current and current_len + added_len > limit:
            chunks.append("\n\n".join(current).strip())
            # Do not overlap fragments of an oversized split block (avoids fake blank lines)
            if current_split[-1] or is_split:
                overlap_blocks: list[str] = []
            else:
                overlap_blocks = _select_overlap_blocks(current, overlap)
            ov_len = sum(len(b) for b in overlap_blocks) + max(0, 2 * (len(overlap_blocks) - 1))
            if overlap_blocks and ov_len + 2 + len(block) <= max_code_block:
                current = [*overlap_blocks, block]
                current_split = [False] * len(overlap_blocks) + [is_split]
                current_len = ov_len + 2 + len(block)
            else:
                current = [block]
                current_split = [is_split]
                current_len = len(block)
        else:
            current.append(block)
            current_split.append(is_split)
            current_len += added_len

    if current:
        chunks.append("\n\n".join(current).strip())

    return chunks


def build_chunks(
    raw_dir: Path | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[ChunkRecord]:
    """Read all configured .rst files and produce deterministic ChunkRecords."""
    raw_dir = raw_dir or settings.raw_docs_dir
    chunk_size = chunk_size or settings.chunk_size_chars
    overlap = overlap if overlap is not None else settings.chunk_overlap_chars

    all_chunks: list[ChunkRecord] = []
    for filename in DOC_FILES:
        file_path = raw_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Missing raw doc file: {file_path}")
        raw_text = file_path.read_text(encoding="utf-8")
        stem = file_path.stem
        sections = parse_rst_sections(raw_text)

        file_idx = 1
        for section_title, body in sections:
            # Skip tiny empty stubs that add retrieval noise
            if len(body) < 80:
                continue
            pieces = _split_paragraphs(body, chunk_size=chunk_size, overlap=overlap)
            for piece in pieces:
                if len(piece) < 60:
                    continue
                chunk_id = f"{stem}_{file_idx:04d}"
                all_chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        source_file=filename,
                        section=section_title,
                        chunk_index=file_idx,
                        text=f"Section: {section_title}\n\n{piece}",
                        char_count=len(piece),
                    )
                )
                file_idx += 1

    return all_chunks


def save_chunks_jsonl(chunks: list[ChunkRecord], out_path: Path | None = None) -> Path:
    out_path = out_path or settings.chunks_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")
    return out_path


def index_chunks_chroma(chunks: list[ChunkRecord]) -> int:
    """Embed chunks locally with sentence-transformers and store in ChromaDB."""
    import chromadb
    from sentence_transformers import SentenceTransformer

    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))

    # Recreate collection cleanly so re-ingestion never leaves stale chunks
    try:
        client.delete_collection(settings.chroma_collection)
    except Exception:
        pass

    collection = client.create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )

    print(f"[ingest] Loading embedding model: {settings.embedding_model}")
    embedder = SentenceTransformer(settings.embedding_model)

    texts = [c.text for c in chunks]
    print(f"[ingest] Embedding {len(texts)} chunks...")
    embeddings = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)

    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        batch = chunks[start:end]
        collection.add(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            embeddings=embeddings[start:end].tolist(),
            metadatas=[
                {
                    "source_file": c.source_file,
                    "section": c.section,
                    "chunk_index": c.chunk_index,
                    "char_count": c.char_count,
                }
                for c in batch
            ],
        )

    return collection.count()


def main() -> None:
    chunks = build_chunks()
    out_path = save_chunks_jsonl(chunks)

    per_file: dict[str, int] = {}
    for c in chunks:
        per_file[c.source_file] = per_file.get(c.source_file, 0) + 1

    print(f"[ingest] Saved {len(chunks)} chunks to {out_path}")
    for fname, count in per_file.items():
        print(f"  - {fname}: {count} chunks")

    indexed = index_chunks_chroma(chunks)
    print(f"[ingest] Indexed {indexed} chunks in ChromaDB ({settings.chroma_dir})")


if __name__ == "__main__":
    main()
