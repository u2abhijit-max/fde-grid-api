"""
Hybrid Vector Search & Grounded RAG Engine (Day 4 - Production RAG)

Features:
- Generates semantic embeddings for SOP chunks using Gemini (`gemini-embedding-001`)
  with asymmetric task types (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`).
- Performs exact in-memory cosine similarity (zero extra heavy dependencies,
  sub-millisecond latency on Render free tier) combined with ANSI relay-code
  and lexical hybrid boosting.
- Gracefully falls back to lexical + ANSI retrieval if embedding APIs hit quota
  or transient limits, reporting `retrieval_mode` for full FDE observability.
- Enforces strict Pydantic JSON grounding (`SOPAnswerResponse`) so Gemini cites
  exact `[SOP-X.Y]` sections and refuses to hallucinate out-of-scope procedures.
"""

import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from google import genai
from google.genai import types
from pydantic import BaseModel

from rag_chunker import SOPChunk, extract_ansi_codes, load_and_chunk_document

# Current GA Gemini embedding and generation models
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
GENERATION_FALLBACKS = ("gemini-2.5-flash", "gemini-2.5-flash-lite")

# Tokenization regex for lexical hybrid scoring (no paired asterisks)
WORD_TOKEN_PATTERN = re.compile(r"[a-z0-9/]+")

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "if", "in", "is", "it", "of", "on", "or", "should",
    "that", "the", "this", "to", "we", "what", "when", "where", "which", "with",
}


class SOPAnswerResponse(BaseModel):
    """Pydantic schema enforcing grounded citations and anti-hallucination behavior."""

    grounded: bool
    answer: str
    cited_sections: list[str]
    safety_warning: Optional[str] = None


@dataclass
class IndexedChunk:
    """Pairs an SOPChunk with its vector embedding and normalized token set."""

    chunk: SOPChunk
    embedding: list[float] = field(default_factory=list)
    token_set: set[str] = field(default_factory=set)


@dataclass
class SOPVectorStore:
    """In-memory vector index state for the bundled 400kV/220kV SOP manual."""

    source_path: str = ""
    source_mtime: float = 0.0
    embedding_model: str = EMBEDDING_MODEL
    has_vectors: bool = False
    status_note: str = "Index not initialized yet."
    items: list[IndexedChunk] = field(default_factory=list)


# Module-level singleton index cache (built once per Render worker lifecycle)
STORE = SOPVectorStore()


def _tokenize(text: str) -> set[str]:
    """Extract normalized non-stopword tokens for lexical hybrid scoring."""
    raw_tokens = WORD_TOKEN_PATTERN.findall(text.lower())
    return {tok for tok in raw_tokens if len(tok) > 1 and tok not in STOP_WORDS}


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute exact normalized cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(pow(a, 2) for a in vec_a))
    norm_b = math.sqrt(sum(pow(b, 2) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def _embed_texts(
    api_key: str,
    texts: list[str],
    task_type: str,
    retries: int = 2,
) -> list[list[float]]:
    """Call Gemini Embeddings API with retry handling on transient errors."""
    client = genai.Client(api_key=api_key)
    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=EMBEDDING_DIM,
    )

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=config,
            )
            vectors = [list(emb.values) for emb in (response.embeddings or [])]
            if len(vectors) != len(texts):
                raise RuntimeError(
                    f"Expected {len(texts)} embeddings, received {len(vectors)}."
                )
            return vectors
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.0 * attempt)

    raise RuntimeError(f"Embedding call failed: {last_error}")


def rebuild_sop_index(sop_path: str, api_key: Optional[str] = None) -> dict:
    """
    Chunk the SOP manual and populate the in-memory vector index.
    Falls back cleanly to lexical-only mode if GEMINI_API_KEY is absent or
    embedding requests fail temporarily.
    """
    if not os.path.exists(sop_path):
        raise FileNotFoundError(f"SOP manual not found at {sop_path}")

    chunks = load_and_chunk_document(sop_path, max_chars=950, overlap_chars=160)
    key = api_key or os.getenv("GEMINI_API_KEY")

    vectors: list[list[float]] = []
    has_vectors = False
    status_note = "Indexed with Gemini vector embeddings."

    if key and chunks:
        try:
            chunk_texts = [c.content for c in chunks]
            vectors = _embed_texts(
                api_key=key,
                texts=chunk_texts,
                task_type="RETRIEVAL_DOCUMENT",
            )
            has_vectors = True
        except Exception as exc:
            status_note = f"Vector embedding unavailable ({exc}); using lexical+ANSI fallback."
            vectors = [[] for _ in chunks]
    else:
        status_note = "GEMINI_API_KEY missing; indexed in lexical+ANSI fallback mode."
        vectors = [[] for _ in chunks]

    indexed_items: list[IndexedChunk] = []
    for chunk, vec in zip(chunks, vectors):
        indexed_items.append(
            IndexedChunk(
                chunk=chunk,
                embedding=vec,
                token_set=_tokenize(f"{chunk.section_title} {chunk.content}"),
            )
        )

    STORE.source_path = sop_path
    STORE.source_mtime = os.path.getmtime(sop_path)
    STORE.has_vectors = has_vectors
    STORE.status_note = status_note
    STORE.items = indexed_items

    return get_index_status()


def ensure_index_ready(sop_path: str, api_key: Optional[str] = None) -> None:
    """Lazily build or refresh the SOP vector index if empty or if file changed."""
    if not os.path.exists(sop_path):
        raise FileNotFoundError(f"SOP manual not found at {sop_path}")

    current_mtime = os.path.getmtime(sop_path)
    needs_build = (
        not STORE.items
        or STORE.source_path != sop_path
        or STORE.source_mtime != current_mtime
        or (not STORE.has_vectors and bool(api_key or os.getenv("GEMINI_API_KEY")))
    )
    if needs_build:
        rebuild_sop_index(sop_path=sop_path, api_key=api_key)


def get_index_status() -> dict:
    """Return operational telemetry about the current in-memory SOP index."""
    return {
        "indexed": len(STORE.items) > 0,
        "total_chunks": len(STORE.items),
        "vector_search_active": STORE.has_vectors,
        "embedding_model": STORE.embedding_model if STORE.has_vectors else None,
        "embedding_dim": EMBEDDING_DIM if STORE.has_vectors else 0,
        "source_file": os.path.basename(STORE.source_path) if STORE.source_path else None,
        "status_note": STORE.status_note,
    }


def retrieve_relevant_chunks(
    question: str,
    sop_path: str,
    top_k: int = 3,
    ansi_code: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[list[dict], str]:
    """
    Rank SOP chunks using hybrid scoring:
    - Primary: Gemini cosine similarity (`RETRIEVAL_QUERY` vs `RETRIEVAL_DOCUMENT`)
    - Boost 1: Exact ANSI protection code match (e.g., 87T, 21, 50BF, 79)
    - Boost 2: Domain keyword overlap for rare technical acronyms (DGA, SFRA, PTW)
    """
    key = api_key or os.getenv("GEMINI_API_KEY")
    ensure_index_ready(sop_path=sop_path, api_key=key)

    query_tokens = _tokenize(question)
    detected_ansi = set(extract_ansi_codes(question))
    if ansi_code:
        detected_ansi.add(ansi_code.strip().upper())

    query_vec: list[float] = []
    retrieval_mode = "lexical_fallback"

    if STORE.has_vectors and key:
        try:
            query_vec = _embed_texts(
                api_key=key,
                texts=[question],
                task_type="RETRIEVAL_QUERY",
            )[0]
            retrieval_mode = "hybrid_vector"
        except Exception:
            retrieval_mode = "lexical_fallback"

    scored_results: list[dict] = []
    for item in STORE.items:
        chunk = item.chunk

        # Optional hard filter when user explicitly provides ?ansi_code=87T
        if ansi_code and ansi_code.strip().upper() not in chunk.ansi_codes:
            continue

        vec_score = (
            _cosine_similarity(query_vec, item.embedding)
            if (query_vec and item.embedding)
            else 0.0
        )

        # Lexical overlap ratio in [0.0, 1.0]
        if query_tokens:
            overlap = len(query_tokens.intersection(item.token_set))
            lexical_score = overlap / len(query_tokens)
        else:
            lexical_score = 0.0

        # Exact ANSI relay code bonus (+0.18 max)
        ansi_overlap = detected_ansi.intersection(set(chunk.ansi_codes))
        ansi_bonus = 0.18 if ansi_overlap else 0.0

        if retrieval_mode == "hybrid_vector":
            combined_score = (0.78 * vec_score) + (0.22 * lexical_score) + ansi_bonus
        else:
            combined_score = (0.75 * lexical_score) + (ansi_bonus * 1.4)

        scored_results.append(
            {
                "chunk_id": chunk.chunk_id,
                "section_id": chunk.section_id,
                "section_title": chunk.section_title,
                "category": chunk.category,
                "ansi_codes": chunk.ansi_codes,
                "voltage_levels": chunk.voltage_levels,
                "score": round(combined_score, 4),
                "vector_score": round(vec_score, 4),
                "lexical_score": round(lexical_score, 4),
                "content": chunk.content,
            }
        )

    scored_results.sort(key=lambda row: row["score"], reverse=True)
    safe_k = max(1, min(top_k, 8))
    return scored_results[:safe_k], retrieval_mode


def _generate_grounded_answer(
    api_key: str,
    question: str,
    retrieved_chunks: list[dict],
    retries_per_model: int = 2,
) -> tuple[SOPAnswerResponse, str, dict[str, int]]:
    """Generate a strictly grounded answer citing only the retrieved SOP excerpts."""
    context_blocks = []
    for idx, ch in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"--- SOURCE {idx} [{ch['section_id']} | {ch['chunk_id']}] "
            f"(Score: {ch['score']}) ---\n{ch['content']}"
        )
    context_text = "\n\n".join(context_blocks)

    prompt = (
        "You are a 400kV/220kV EHV Substation Protection & Control SOP Assistant.\n"
        "Answer the engineer's question STRICTLY using ONLY the SOP excerpts below.\n\n"
        "MANDATORY GROUNDING RULES:\n"
        "1. Every factual or procedural statement MUST include an inline citation "
        "in brackets matching the source section ID, e.g., [SOP-3.1] or [SOP-2.2].\n"
        "2. If the provided SOP excerpts do NOT contain enough information to answer "
        "the question safely, set grounded=false and explicitly state that the procedure "
        "is not covered in the bundled SOP manual—NEVER invent relay settings, pickup "
        "values, or energizing permissions.\n"
        "3. Populate cited_sections with the unique SOP IDs you actually relied on "
        "(e.g., ['SOP-3.1']).\n"
        "4. If any excerpt mentions a CRITICAL no-charging rule, PTW/LOTO requirement, "
        "or SLDC clearance requirement, summarize it concisely in safety_warning.\n\n"
        f"SOP EXCERPTS:\n{context_text}\n\n"
        f"ENGINEER QUESTION:\n{question}"
    )

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=SOPAnswerResponse,
        temperature=0.1,
    )

    last_error = None
    for model_name in GENERATION_FALLBACKS:
        for attempt in range(1, retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                if not response.text:
                    raise RuntimeError("Empty JSON response returned by Gemini.")
                parsed = SOPAnswerResponse.model_validate_json(response.text)
                meta = getattr(response, "usage_metadata", None)
                usage = {
                    "prompt_tokens": int(getattr(meta, "prompt_token_count", 0) or 0) if meta else 0,
                    "output_tokens": int(getattr(meta, "candidates_token_count", 0) or 0) if meta else 0,
                    "total_tokens": int(getattr(meta, "total_token_count", 0) or 0) if meta else 0,
                }
                return parsed, model_name, usage
            except Exception as exc:
                last_error = exc
                err_upper = str(exc).upper()
                is_transient = any(
                    code in err_upper
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED", "TIMEOUT")
                )
                if not is_transient:
                    raise
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"All Gemini models failed for RAG generation: {last_error}")


def answer_sop_query(
    question: str,
    sop_path: str,
    top_k: int = 3,
    ansi_code: Optional[str] = None,
    api_key: Optional[str] = None,
) -> dict:
    """
    End-to-end Day 4 RAG pipeline:
    1. Hybrid retrieve top-K SOP chunks.
    2. Enforce minimum relevance gate (blocks out-of-domain queries cleanly).
    3. Synthesize strictly cited answer with Gemini + Pydantic schema.
    4. Return answer, citations, retrieved evidence, and latency telemetry.
    """
    started_at = time.perf_counter()
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question cannot be empty.")

    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured in Render Environment Variables.")

    retrieved, retrieval_mode = retrieve_relevant_chunks(
        question=clean_question,
        sop_path=sop_path,
        top_k=top_k,
        ansi_code=ansi_code,
        api_key=key,
    )

    # Hard guard when filter yields zero chunks or similarity is clearly unrelated
    top_score = retrieved[0]["score"] if retrieved else 0.0
    min_threshold = 0.32 if retrieval_mode == "hybrid_vector" else 0.08
    if not retrieved or top_score < min_threshold:
        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 1)
        return {
            "question": clean_question,
            "grounded": False,
            "answer": (
                "No relevant procedure was found in the bundled 400kV/220kV Substation SOP "
                "Manual for this query. Please consult the OEM relay manual or P&T division."
            ),
            "cited_sections": [],
            "safety_warning": "Do not proceed with EHV switching or relay changes without verified SOP clearance.",
            "retrieval_mode": retrieval_mode,
            "model_used": None,
            "latency_ms": elapsed_ms,
            "token_usage": {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "sources": retrieved,
        }

    rag_answer, model_used, token_usage = _generate_grounded_answer(
        api_key=key,
        question=clean_question,
        retrieved_chunks=retrieved,
    )

    elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 1)
    return {
        "question": clean_question,
        "grounded": rag_answer.grounded,
        "answer": rag_answer.answer,
        "cited_sections": rag_answer.cited_sections,
        "safety_warning": rag_answer.safety_warning,
        "retrieval_mode": retrieval_mode,
        "model_used": model_used,
        "latency_ms": elapsed_ms,
        "token_usage": token_usage,
        "sources": [
            {
                "chunk_id": item["chunk_id"],
                "section_id": item["section_id"],
                "section_title": item["section_title"],
                "ansi_codes": item["ansi_codes"],
                "score": item["score"],
                "vector_score": item["vector_score"],
                "excerpt": item["content"][:280] + ("..." if len(item["content"]) > 280 else ""),
            }
            for item in retrieved
        ],
    }


def retrieve_sop_context_for_faults(
    fault_events: list[dict],
    sop_path: str,
    top_k_per_fault: int = 2,
    max_total_chunks: int = 6,
    api_key: Optional[str] = None,
) -> tuple[list[dict], str]:
    """
    Day 5 Telemetry-to-SOP Retriever:
    Deduplicates active fault patterns, generates a single batched Gemini embedding
    call for all unique patterns, merges top-matching SOP chunks, and always includes
    SOP-5.2 (Severity Classification Matrix) when present so shift severity is grounded.
    """
    if not fault_events or not os.path.exists(sop_path):
        return [], "unavailable"

    key = api_key or os.getenv("GEMINI_API_KEY")
    ensure_index_ready(sop_path=sop_path, api_key=key)

    # Deduplicate fault signatures to keep latency low and avoid redundant embedding calls
    grouped_patterns: dict[tuple[str, str, str], dict] = {}
    for ev in fault_events:
        zone = str(ev.get("zone") or "").strip()
        relay = str(ev.get("relay") or "").strip()
        status = str(ev.get("status") or "").strip()
        feeder = str(ev.get("feeder") or "Unknown Feeder").strip()
        fault_type = str(ev.get("fault_type") or "").strip()
        remarks = str(ev.get("remarks") or "").strip()

        signature = (zone.lower(), relay.lower(), status.lower())
        if signature not in grouped_patterns:
            query_text = (
                f"Substation protection SOP response and mandatory testing for "
                f"{zone} {relay} trip ({status}, {fault_type}) on {feeder}. {remarks}"
            ).strip()
            grouped_patterns[signature] = {
                "query": query_text,
                "feeders": [feeder],
                "tokens": _tokenize(query_text),
                "ansi_codes": set(extract_ansi_codes(query_text)),
            }
        elif feeder not in grouped_patterns[signature]["feeders"]:
            grouped_patterns[signature]["feeders"].append(feeder)

    patterns = list(grouped_patterns.values())[:8]
    pattern_queries = [p["query"] for p in patterns]

    # Single batched embedding request for all unique fault patterns
    query_vectors: list[list[float]] = []
    retrieval_mode = "lexical_fallback"
    if STORE.has_vectors and key and pattern_queries:
        try:
            query_vectors = _embed_texts(
                api_key=key,
                texts=pattern_queries,
                task_type="RETRIEVAL_QUERY",
            )
            retrieval_mode = "hybrid_vector"
        except Exception:
            query_vectors = [[] for _ in patterns]
            retrieval_mode = "lexical_fallback"
    else:
        query_vectors = [[] for _ in patterns]

    merged_by_chunk: dict[str, dict] = {}
    for pattern, q_vec in zip(patterns, query_vectors):
        scored_for_pattern: list[dict] = []
        q_tokens = pattern["tokens"]
        q_ansi = pattern["ansi_codes"]

        for item in STORE.items:
            chunk = item.chunk
            vec_score = (
                _cosine_similarity(q_vec, item.embedding)
                if (q_vec and item.embedding)
                else 0.0
            )
            lexical_score = (
                len(q_tokens.intersection(item.token_set)) / len(q_tokens)
                if q_tokens
                else 0.0
            )
            ansi_bonus = 0.18 if q_ansi.intersection(set(chunk.ansi_codes)) else 0.0

            if retrieval_mode == "hybrid_vector":
                combined = (0.78 * vec_score) + (0.22 * lexical_score) + ansi_bonus
            else:
                combined = (0.75 * lexical_score) + (ansi_bonus * 1.4)

            scored_for_pattern.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "section_id": chunk.section_id,
                    "section_title": chunk.section_title,
                    "category": chunk.category,
                    "ansi_codes": chunk.ansi_codes,
                    "score": round(combined, 4),
                    "vector_score": round(vec_score, 4),
                    "content": chunk.content,
                }
            )

        scored_for_pattern.sort(key=lambda row: row["score"], reverse=True)
        for top_row in scored_for_pattern[: max(1, top_k_per_fault)]:
            cid = top_row["chunk_id"]
            if cid not in merged_by_chunk:
                top_row["matched_feeders"] = list(pattern["feeders"])
                merged_by_chunk[cid] = top_row
            else:
                if top_row["score"] > merged_by_chunk[cid]["score"]:
                    merged_by_chunk[cid]["score"] = top_row["score"]
                    merged_by_chunk[cid]["vector_score"] = top_row["vector_score"]
                for fdr in pattern["feeders"]:
                    if fdr not in merged_by_chunk[cid]["matched_feeders"]:
                        merged_by_chunk[cid]["matched_feeders"].append(fdr)

    ranked = sorted(merged_by_chunk.values(), key=lambda row: row["score"], reverse=True)
    selected = ranked[: max(1, max_total_chunks)]

    # Always include SOP-5.2 (Severity Classification Matrix) if available so severity is SOP-grounded
    if not any(ch["section_id"] == "SOP-5.2" for ch in selected):
        for item in STORE.items:
            if item.chunk.section_id == "SOP-5.2":
                matrix_chunk = {
                    "chunk_id": item.chunk.chunk_id,
                    "section_id": item.chunk.section_id,
                    "section_title": item.chunk.section_title,
                    "category": item.chunk.category,
                    "ansi_codes": item.chunk.ansi_codes,
                    "score": 1.0,
                    "vector_score": 0.0,
                    "matched_feeders": ["All Shift Events (Severity Policy)"],
                    "content": item.chunk.content,
                }
                if len(selected) >= max_total_chunks:
                    selected[-1] = matrix_chunk
                else:
                    selected.append(matrix_chunk)
                break

    return selected, retrieval_mode
