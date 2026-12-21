"""
Section-Aware Document Ingestion & Chunking Pipeline (Day 3 — Production RAG)

Splits 400kV/220kV substation SOP manuals (Markdown, plain text, or optional PDF)
along semantic heading boundaries first, then applies overlapping sliding-window
sub-chunking only when an individual section exceeds max_chars.

Every produced chunk carries deterministic citation metadata:
- chunk_id       (e.g., "SOP-3.1-C01")
- source_file    (filename for grounded citations)
- category       (parent section title)
- section_id     (e.g., "SOP-3.1")
- section_title  (full heading title)
- ansi_codes     (detected relay protection codes such as 21, 50/51, 87T, 79, 50BF)
- voltage_levels (detected EHV/HV levels such as 400kV, 220kV)
- char_count & token_estimate
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Optional

# Regex patterns for Markdown headings, numbered categories, and SOP section IDs
MD_HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.+?)\s{0,5}$")
PLAIN_CATEGORY_PATTERN = re.compile(r"^\d+\.\s+[A-Z][^.\n]{3,85}$")
SOP_ID_PATTERN = re.compile(r"^(SOP-\d+(?:\.\d+){0,3})\b[:\s\-—]{0,4}(.*)$", re.IGNORECASE)
PLAIN_SOP_HEADING_PATTERN = re.compile(r"^(SOP-\d+(?:\.\d+){0,3})\s{0,3}[:\-—]\s{0,3}(.+)$", re.IGNORECASE)

# Extract standard ANSI protection codes without matching unrelated numbers (dates, distances)
ANSI_CODE_PATTERN = re.compile(
    r"(?:\b(?:50/51N?|50BF|51N|67N|87T|87B|87L)\b"
    r"|\((21|50|51|63|64|79|86|95)\)"
    r"|\b(?:Relay|ANSI)\s+(21|50|51|63|64|79|86)\b)"
)

# Extract substation nominal voltage classes
VOLTAGE_PATTERN = re.compile(r"\b(400|220|132|66|33|11)\s{0,2}kV\b", re.IGNORECASE)


@dataclass
class SOPChunk:
    """Single retrievable document chunk with grounded citation metadata."""

    chunk_id: str
    source_file: str
    category: str
    section_id: str
    section_title: str
    part_index: int
    total_parts: int
    ansi_codes: list[str]
    voltage_levels: list[str]
    char_count: int
    token_estimate: int
    content: str

    def to_dict(self) -> dict:
        """Serialize chunk metadata and text into a JSON-compatible dictionary."""
        return asdict(self)


def extract_ansi_codes(text: str) -> list[str]:
    """Extract sorted unique ANSI relay protection codes mentioned in text."""
    found: set[str] = set()
    for match in ANSI_CODE_PATTERN.finditer(text):
        code = match.group(1) or match.group(2) or match.group(0).strip()
        found.add(code.upper())
    return sorted(found)


def extract_voltage_levels(text: str) -> list[str]:
    """Extract sorted unique voltage levels normalized as '<value>kV'."""
    return sorted({f"{match.group(1)}kV" for match in VOLTAGE_PATTERN.finditer(text)})


def read_document_text(file_path: str) -> str:
    """
    Read raw text from a .md, .txt, or .pdf file.
    Uses stdlib file I/O for text/Markdown and optional pypdf for PDFs.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"SOP document not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext in (".md", ".markdown", ".txt"):
        with open(file_path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader  # Optional dependency for PDF manuals
        except ImportError as exc:
            raise RuntimeError(
                "PDF ingestion requires the 'pypdf' package. "
                "Install it with `pip install pypdf` or upload a .md / .txt file."
            ) from exc

        reader = PdfReader(file_path)
        pages_text: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_content = (page.extract_text() or "").strip()
            if page_content:
                pages_text.append(f"\n<!-- Page {idx} -->\n{page_content}")
        return "\n".join(pages_text)

    raise ValueError(f"Unsupported file format '{ext}'. Use .md, .txt, or .pdf.")


def _parse_section_heading(heading_text: str, fallback_num: int) -> tuple[str, str]:
    """Split a heading like 'SOP-3.1: Transformer Differential' into (id, title)."""
    clean_heading = heading_text.strip()
    sop_match = SOP_ID_PATTERN.match(clean_heading)
    if sop_match:
        sec_id = sop_match.group(1).upper()
        title = sop_match.group(2).strip() or clean_heading
        return sec_id, title
    return f"SEC-{fallback_num:02d}", clean_heading


def _split_into_sections(raw_text: str) -> list[dict]:
    """
    Parse raw document text into logical sections using Markdown headings (#, ##, ###)
    or plain-text SOP lines (e.g., 'SOP-2.1: ...').

    Header-only parent headings are stored as `category` context rather than
    producing empty chunks.
    """
    sections: list[dict] = []
    current_category = "General Reference"
    current_id = "DOC-00"
    current_title = "Document Overview"
    buffer_lines: list[str] = []
    fallback_counter = 1

    def flush_buffer() -> None:
        nonlocal fallback_counter
        body = "\n".join(buffer_lines).strip()
        # Strip horizontal rule dividers and HTML page comments when checking emptiness
        meaningful_body = re.sub(r"(?m)^\s*---+\s*$", "", body)
        meaningful_body = re.sub(r"<!--.*?-->", "", meaningful_body, flags=re.DOTALL).strip()
        if len(meaningful_body) >= 30:
            sections.append(
                {
                    "category": current_category,
                    "section_id": current_id,
                    "section_title": current_title,
                    "content": meaningful_body,
                }
            )
            fallback_counter += 1
        buffer_lines.clear()

    for line in raw_text.splitlines():
        clean_line = line.strip()
        md_match = MD_HEADING_PATTERN.match(line)
        plain_sop_match = PLAIN_SOP_HEADING_PATTERN.match(clean_line)
        plain_cat_match = PLAIN_CATEGORY_PATTERN.match(clean_line)

        if md_match:
            level = len(md_match.group(1))
            heading_text = md_match.group(2).strip()

            flush_buffer()

            if level == 1:
                current_category = heading_text
                current_id = "DOC-00"
                current_title = heading_text
            elif level == 2:
                current_category = heading_text
                current_id, current_title = _parse_section_heading(heading_text, fallback_counter)
            else:
                current_id, current_title = _parse_section_heading(heading_text, fallback_counter)
            continue

        if plain_sop_match:
            flush_buffer()
            current_id = plain_sop_match.group(1).upper()
            current_title = plain_sop_match.group(2).strip()
            continue

        if plain_cat_match:
            flush_buffer()
            current_category = clean_line
            current_id, current_title = _parse_section_heading(clean_line, fallback_counter)
            continue

        buffer_lines.append(line)

    flush_buffer()
    return sections


def _split_with_overlap(text: str, max_chars: int = 950, overlap_chars: int = 160) -> list[str]:
    """
    Split an oversized section into overlapping windows while preferring natural
    paragraph, line, sentence, or word boundaries.
    """
    clean_text = text.strip()
    if len(clean_text) <= max_chars:
        return [clean_text]

    # Safety clamp so overlap can never prevent forward progress
    if overlap_chars >= max_chars:
        overlap_chars = max_chars // 4

    chunks: list[str] = []
    start = 0
    total_len = len(clean_text)

    while start < total_len:
        end = min(start + max_chars, total_len)

        # Snap cut point back to a natural separator in the second half of the window
        if end < total_len:
            search_floor = start + (max_chars // 2)
            cut_pos = -1
            for sep in ("\n\n", "\n", ". ", " "):
                candidate = clean_text.rfind(sep, search_floor, end)
                if candidate > cut_pos:
                    cut_pos = candidate + (len(sep) if sep == ". " else 0)
                    if sep in ("\n\n", "\n", ". "):
                        break
            if cut_pos > start:
                end = cut_pos

        piece = clean_text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        # Step backward by overlap_chars, snapping forward to a word boundary
        next_start = max(end - overlap_chars, start + 1)
        space_pos = clean_text.find(" ", next_start, end)
        if space_pos != -1 and space_pos + 1 < end:
            next_start = space_pos + 1

        start = next_start

    return chunks


def chunk_sop_text(
    raw_text: str,
    source_file: str = "substation_sop.md",
    max_chars: int = 950,
    overlap_chars: int = 160,
) -> list[SOPChunk]:
    """
    Convert raw SOP text into enriched, section-aware SOPChunk objects ready for
    embedding and vector indexing (Day 4).
    """
    sections = _split_into_sections(raw_text)
    all_chunks: list[SOPChunk] = []

    for sec in sections:
        header_context = f"{sec['section_id']}: {sec['section_title']}"
        pieces = _split_with_overlap(
            sec["content"],
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        total_parts = len(pieces)

        for idx, piece in enumerate(pieces, start=1):
            # Prefix each chunk with its section title so embeddings retain context
            enriched_text = f"[{header_context}]\n{piece}"
            combined_meta_text = f"{header_context} {sec['category']} {piece}"

            all_chunks.append(
                SOPChunk(
                    chunk_id=f"{sec['section_id']}-C{idx:02d}",
                    source_file=source_file,
                    category=sec["category"],
                    section_id=sec["section_id"],
                    section_title=sec["section_title"],
                    part_index=idx,
                    total_parts=total_parts,
                    ansi_codes=extract_ansi_codes(combined_meta_text),
                    voltage_levels=extract_voltage_levels(combined_meta_text),
                    char_count=len(enriched_text),
                    token_estimate=max(1, len(enriched_text) // 4),
                    content=enriched_text,
                )
            )

    return all_chunks


def load_and_chunk_document(
    file_path: str,
    max_chars: int = 950,
    overlap_chars: int = 160,
    source_label: Optional[str] = None,
) -> list[SOPChunk]:
    """Read a document from disk (.md, .txt, or .pdf) and return structured SOPChunks."""
    raw_text = read_document_text(file_path)
    source_name = source_label or os.path.basename(file_path)
    return chunk_sop_text(
        raw_text=raw_text,
        source_file=source_name,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )


def save_chunks_json(chunks: list[SOPChunk], output_path: str = "sop_chunks.json") -> str:
    """Persist chunked SOP output to JSON for inspection or downstream indexing."""
    payload = {
        "total_chunks": len(chunks),
        "chunks": [chunk.to_dict() for chunk in chunks],
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return output_path


if __name__ == "__main__":
    default_sop = os.path.join(os.path.dirname(os.path.abspath(__file__)), "substation_sop.md")
    try:
        generated_chunks = load_and_chunk_document(default_sop)
        out_file = save_chunks_json(generated_chunks, "sop_chunks.json")
        print(f"[rag-chunker] Parsed {len(generated_chunks)} chunks -> {out_file}\n")
        for item in generated_chunks:
            print(
                f"  - {item.chunk_id:<12} | ANSI={item.ansi_codes} | "
                f"kV={item.voltage_levels} | ~{item.token_estimate} tok | {item.section_title}"
            )
    except Exception as exc:
        print(f"[rag-chunker] Error: {exc}")
