"""Corpus loading, paragraph chunking, deduplication, and stratified sampling."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SUPPORTED_EXTENSIONS = {".jsonl", ".txt", ".md"}
FALLBACK_TEXT_FIELDS = ("text", "content", "paragraph", "body")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class CorpusChunk:
    doc_id: str
    text: str
    source: str


def _normalize_for_dedup(text: str) -> str:
    return " ".join(text.split()).strip().lower()


def _content_hash(text: str) -> str:
    return hashlib.sha1(_normalize_for_dedup(text).encode("utf-8")).hexdigest()[:16]


def split_text_into_chunks(
    raw_text: str,
    min_chars: int = 80,
    max_chars: int = 1800,
) -> list[str]:
    """Split raw text into paragraph-sized chunks within [min_chars, max_chars]."""
    raw_paragraphs = re.split(r"\r?\n\s*\r?\n", raw_text.strip())
    chunks: list[str] = []

    for para in raw_paragraphs:
        cleaned = re.sub(r"[ \t]+", " ", para.strip())
        if not cleaned:
            continue
        if len(cleaned) <= max_chars:
            if len(cleaned) >= min_chars:
                chunks.append(cleaned)
            continue

        # Break overly long paragraphs along sentence boundaries.
        sentences = _SENTENCE_SPLIT_RE.split(cleaned)
        buf: list[str] = []
        buf_len = 0
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                # Flush current buffer, then hard-slice long sentence on whitespace.
                if buf:
                    joined = " ".join(buf)
                    if len(joined) >= min_chars:
                        chunks.append(joined)
                    buf, buf_len = [], 0
                start = 0
                while start < len(sent):
                    end = min(len(sent), start + max_chars)
                    if end < len(sent):
                        space_idx = sent.rfind(" ", start, end)
                        if space_idx > start + min_chars // 2:
                            end = space_idx
                    piece = sent[start:end].strip()
                    if len(piece) >= min_chars:
                        chunks.append(piece)
                    start = end
                continue

            extra = len(sent) + (1 if buf else 0)
            if buf and buf_len + extra > max_chars:
                joined = " ".join(buf)
                if len(joined) >= min_chars:
                    chunks.append(joined)
                buf = [sent]
                buf_len = len(sent)
            else:
                buf.append(sent)
                buf_len += extra

        if buf:
            joined = " ".join(buf)
            if len(joined) >= min_chars:
                chunks.append(joined)

    # Fallback if text had no paragraphs meeting min_chars (e.g. short lines/dialogue).
    if not chunks and raw_text.strip():
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        buf = []
        buf_len = 0
        for ln in lines:
            extra = len(ln) + (1 if buf else 0)
            if buf and buf_len + extra > max_chars:
                joined = "\n".join(buf)
                if len(joined) >= min_chars:
                    chunks.append(joined)
                buf = [ln]
                buf_len = len(ln)
            else:
                buf.append(ln)
                buf_len += extra
        if buf:
            joined = "\n".join(buf)
            if len(joined) >= min_chars:
                chunks.append(joined)

    return chunks


def _extract_jsonl_text(obj: dict, primary_field: str) -> str | None:
    if primary_field in obj and isinstance(obj[primary_field], str):
        return obj[primary_field]
    for key in FALLBACK_TEXT_FIELDS:
        val = obj.get(key)
        if isinstance(val, str):
            return val
    return None


def _load_file_chunks(
    file_path: Path,
    source_label: str,
    text_field: str,
    min_chars: int,
    max_chars: int,
) -> list[CorpusChunk]:
    results: list[CorpusChunk] = []
    suffix = file_path.suffix.lower()

    if suffix == ".jsonl":
        with file_path.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    continue
                raw = _extract_jsonl_text(obj, text_field)
                if not raw:
                    continue
                base_id = str(obj.get("doc_id") or obj.get("id") or f"{source_label}:{idx}")
                src = str(obj.get("source") or obj.get("domain") or source_label)
                subchunks = split_text_into_chunks(raw, min_chars=min_chars, max_chars=max_chars)
                if not subchunks and len(raw.strip()) >= min_chars:
                    subchunks = [raw.strip()[:max_chars]]
                for sub_idx, text in enumerate(subchunks):
                    doc_id = base_id if len(subchunks) == 1 else f"{base_id}#c{sub_idx}"
                    results.append(CorpusChunk(doc_id=doc_id, text=text, source=src))
    else:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        subchunks = split_text_into_chunks(raw, min_chars=min_chars, max_chars=max_chars)
        for idx, text in enumerate(subchunks):
            doc_id = f"{source_label}:{idx}"
            results.append(CorpusChunk(doc_id=doc_id, text=text, source=source_label))

    return results


def _discover_files(corpus_path: Path) -> list[Path]:
    if corpus_path.is_file():
        return [corpus_path]
    if not corpus_path.is_dir():
        raise FileNotFoundError(f"Corpus path not found: {corpus_path}")
    files = [
        p for p in corpus_path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    files.sort(key=lambda p: p.relative_to(corpus_path).as_posix())
    if not files:
        raise ValueError(
            f"No supported corpus files ({sorted(SUPPORTED_EXTENSIONS)}) found in {corpus_path}"
        )
    return files


def _deduplicate_chunks(chunks: Iterable[CorpusChunk]) -> list[CorpusChunk]:
    """Ensure identical paragraphs never receive duplicate doc_ids across splits."""
    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    unique: list[CorpusChunk] = []
    for ch in chunks:
        h = _content_hash(ch.text)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        doc_id = ch.doc_id
        if doc_id in seen_ids:
            doc_id = f"{doc_id}_{h[:6]}"
        seen_ids.add(doc_id)
        unique.append(CorpusChunk(doc_id=doc_id, text=ch.text, source=ch.source))
    return unique


def load_corpus(
    corpus_path: str | Path,
    text_field: str = "text",
    max_chunks: int = 3000,
    min_chunk_chars: int = 80,
    max_chunk_chars: int = 1800,
    seed: int = 42,
) -> list[CorpusChunk]:
    """Load, deduplicate, and deterministically sample chunks from file or directory."""
    root = Path(corpus_path)
    files = _discover_files(root)

    by_source: dict[str, list[CorpusChunk]] = {}
    for fpath in files:
        label = fpath.relative_to(root).as_posix() if root.is_dir() else fpath.name
        loaded = _load_file_chunks(
            fpath,
            source_label=label,
            text_field=text_field,
            min_chars=min_chunk_chars,
            max_chars=max_chunk_chars,
        )
        for ch in loaded:
            by_source.setdefault(ch.source, []).append(ch)

    # Deduplicate globally before sampling.
    all_flat: list[CorpusChunk] = []
    for src in sorted(by_source.keys()):
        all_flat.extend(by_source[src])
    deduped = _deduplicate_chunks(all_flat)

    if not deduped:
        raise ValueError(
            f"No valid chunks (>= {min_chunk_chars} chars) extracted from {corpus_path}"
        )

    if max_chunks <= 0 or len(deduped) <= max_chunks:
        return deduped

    # Stratified round-robin sampling across sources so genres remain balanced.
    rng = random.Random(seed)
    grouped: dict[str, list[CorpusChunk]] = {}
    for ch in deduped:
        grouped.setdefault(ch.source, []).append(ch)

    for src_chunks in grouped.values():
        rng.shuffle(src_chunks)

    source_keys = sorted(grouped.keys())
    sampled: list[CorpusChunk] = []
    indices = {k: 0 for k in source_keys}
    while len(sampled) < max_chunks:
        progressed = False
        for k in source_keys:
            idx = indices[k]
            bucket = grouped[k]
            if idx < len(bucket):
                sampled.append(bucket[idx])
                indices[k] = idx + 1
                progressed = True
                if len(sampled) >= max_chunks:
                    break
        if not progressed:
            break

    return sampled
