"""
Ford F-150 RAG — Ingestion Pipeline
=====================================
Converts the Ford F-150 Workshop Manual PDF into a Qdrant vector collection
via three sequential stages:

  1. Parse   — Extract and structure text blocks from the PDF
  2. Chunk   — Split blocks into token-limited, overlapping chunks → chunks.jsonl
  3. Embed   — Generate Gemini embeddings per chunk → embedded_chunks.jsonl
  4. Upload  — Upsert all vectors + payloads into Qdrant

Usage:
  python ingestion.py                        # run all stages
  python ingestion.py --stage parse          # only parse
  python ingestion.py --stage chunk          # only chunk (requires chunks.jsonl)
  python ingestion.py --stage embed          # only embed  (requires chunks.jsonl)
  python ingestion.py --stage upload         # only upload (requires embedded_chunks.jsonl)
  python ingestion.py --pdf custom_path.pdf  # override PDF path
"""

import os
import re
import json
import time
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# ── Load environment variables ─────────────────────────────────────────────────
load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
QDRANT_URL     = os.environ.get("QDRANT_URL")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")

# ── Configuration ──────────────────────────────────────────────────────────────
PDF_PATH        = "[English] Cybersecurity Handbook for Civil Society Organizations-compressed.pdf"
PAGE_RANGE      = None          # None = all pages; or (start, end) tuple
CHUNKS_FILE     = "chunks.jsonl"
EMBEDDED_FILE   = "embedded_chunks.jsonl"
COLLECTION_NAME = "Cybersecurity"
VECTOR_DIM      = 3072
BATCH_SIZE      = 20            # Qdrant upsert batch size (small to avoid write timeouts)

# Chunking hyper-params
MAX_TOKENS      = 512
OVERLAP_TOKENS  = 64
WORDS_PER_TOKEN = 1.35

# Models
EMBEDDING_MODEL = "models/gemini-embedding-001"

# ── Noise filters & heading regexes ───────────────────────────────────────────
NOISE_RE = [
    re.compile(r"^\d{4}\s+F-150\s+Workshop\s+Manual", re.I),
    re.compile(r"^Page\s+\d+\s+(sur|of)\s+\d+", re.I),
    re.compile(r"^file:///"),
    re.compile(r"^\d{4}-\d{2}-\d{2}$", re.I),
    re.compile(r"^repair4less\s*$", re.I),
    re.compile(r"^\(cid:\d+\)\s*$"),
]
CID_RE = re.compile(r"\(cid:\d+\)")

H1_RE = re.compile(r"^SECTION\s+[\dA-Z][\dA-Z\-]*[:]", re.I)
H2_RE = re.compile(r"^[A-Z][A-Z\s/\-]{6,}$")
H3_RE = re.compile(r"^([A-Z][a-zA-Z\s\-/—]{3,60})$")


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — PARSE PDF
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ParsedBlock:
    section:    str
    subsection: str
    heading:    str
    paragraphs: list
    page_start: int
    page_end:   int


def heading_level(line: str) -> Optional[int]:
    s = line.strip()
    if H1_RE.match(s):                          return 1
    if H2_RE.match(s) and len(s.split()) <= 7:  return 2
    if H3_RE.match(s) and len(s.split()) <= 8:  return 3
    return None


def clean_page(raw: str) -> list:
    out = []
    for line in raw.splitlines():
        if any(p.search(line.strip()) for p in NOISE_RE):
            continue
        line = CID_RE.sub("•", line).rstrip()
        if line.strip():
            out.append(line)
    return out


def split_paragraphs(text: str) -> list:
    paras = re.split(r"\n{2,}", text.strip())
    return [p.strip() for p in paras if p.strip()]


def parse_pdf(pdf_path: str, page_range=None) -> list:
    """Parse the PDF into a list of ParsedBlock objects."""
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("pdfplumber is required. Install it with: pip install pdfplumber")

    parsed_blocks = []
    section = "PREAMBLE"
    subsection = ""
    heading = ""
    page_buf = []
    block_page_start = 1

    def flush(current_page: int):
        nonlocal section, subsection, heading, block_page_start, page_buf
        if not page_buf:
            return
        text  = "\n".join(page_buf)
        paras = split_paragraphs(text)
        if paras:
            parsed_blocks.append(ParsedBlock(
                section=section,
                subsection=subsection,
                heading=heading,
                paragraphs=paras,
                page_start=block_page_start,
                page_end=current_page,
            ))
        page_buf.clear()

    print(f"[Parse] Opening: {pdf_path}")
    t0 = time.time()

    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        start_p, end_p = page_range or (1, total)
        start_p = max(1, start_p)
        end_p   = min(total, end_p)
        print(f"[Parse] Pages {start_p}–{end_p} of {total}")

        for page_num, page in enumerate(pdf.pages[start_p - 1: end_p], start=start_p):
            raw   = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
            lines = clean_page(raw)

            for line in lines:
                level = heading_level(line)
                if level == 1:
                    flush(page_num)
                    section    = line.strip()
                    subsection = ""
                    heading    = ""
                    block_page_start = page_num
                elif level == 2:
                    flush(page_num)
                    subsection = line.strip()
                    heading    = ""
                    block_page_start = page_num
                elif level == 3:
                    flush(page_num)
                    heading = line.strip()
                    block_page_start = page_num
                else:
                    page_buf.append(line)

            if page_num % 100 == 0:
                print(f"  … page {page_num}/{end_p}  ({time.time() - t0:.1f}s)")

        flush(end_p)

    print(f"\n[Parse] Done in {time.time() - t0:.1f}s — {len(parsed_blocks)} blocks extracted.")
    return parsed_blocks


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — CHUNK
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Chunk:
    chunk_id:   int
    section:    str
    subsection: str
    heading:    str
    text:       str
    page_start: int
    page_end:   int
    token_est:  int


def _token_est(text: str) -> int:
    return max(1, int(len(text.split()) * WORDS_PER_TOKEN))


def make_chunks(
    paragraphs: list,
    section: str,
    subsection: str,
    heading: str,
    page_start: int,
    page_end: int,
    max_tokens: int,
    overlap_tokens: int,
    chunk_id_start: int,
) -> list:
    chunks = []
    cid    = chunk_id_start
    buf    = []
    buf_t  = 0

    def flush(buf_list: list):
        nonlocal cid
        if not buf_list:
            return
        text = "\n\n".join(buf_list)
        chunks.append(Chunk(
            chunk_id=cid,
            section=section,
            subsection=subsection,
            heading=heading,
            text=text,
            page_start=page_start,
            page_end=page_end,
            token_est=_token_est(text),
        ))
        cid += 1

    for para in paragraphs:
        pt = _token_est(para)

        # Paragraph exceeds max → hard-split by sentence
        if pt > max_tokens:
            flush(buf)
            buf, buf_t = [], 0
            sentences  = re.split(r"(?<=[.!?])\s+", para)
            sub, sub_t = [], 0
            for sent in sentences:
                st = _token_est(sent)
                if sub_t + st > max_tokens and sub:
                    flush(sub)
                    sub   = sub[-2:] if len(sub) >= 2 else sub[:]
                    sub_t = sum(_token_est(s) for s in sub)
                sub.append(sent)
                sub_t += st
            if sub:
                flush(sub)
            continue

        if buf_t + pt > max_tokens:
            flush(buf)
            # carry overlap
            overlap_buf, overlap_t = [], 0
            for p in reversed(buf):
                pt2 = _token_est(p)
                if overlap_t + pt2 > overlap_tokens:
                    break
                overlap_buf.insert(0, p)
                overlap_t += pt2
            buf, buf_t = overlap_buf[:], overlap_t

        buf.append(para)
        buf_t += pt

    flush(buf)
    return chunks


def run_chunk(blocks: list, output_path: str) -> list:
    """Chunk parsed blocks and write to JSONL."""
    print(f"[Chunk] Processing {len(blocks)} blocks…")
    t0 = time.time()

    all_chunks   = []
    current_id   = 0

    for block in blocks:
        new = make_chunks(
            paragraphs=block.paragraphs,
            section=block.section,
            subsection=block.subsection,
            heading=block.heading,
            page_start=block.page_start,
            page_end=block.page_end,
            max_tokens=MAX_TOKENS,
            overlap_tokens=OVERLAP_TOKENS,
            chunk_id_start=current_id,
        )
        all_chunks.extend(new)
        current_id += len(new)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    sizes = [c.token_est for c in all_chunks]
    avg   = sum(sizes) / len(sizes) if sizes else 0
    print(f"[Chunk] Done in {time.time() - t0:.1f}s")
    print(f"  Total chunks : {len(all_chunks)}")
    print(f"  Token range  : {min(sizes) if sizes else 0}–{max(sizes) if sizes else 0}  avg {avg:.0f}")
    print(f"  Saved to     : {out.absolute()}")
    return all_chunks


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — EMBED
# ══════════════════════════════════════════════════════════════════════════════

def run_embed(input_path: str, output_path: str):
    """Generate Gemini embeddings for every chunk; supports resume."""
    import google.generativeai as genai

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY not set. Add it to your .env file.")
    genai.configure(api_key=GEMINI_API_KEY)

    # Resume: find already-processed chunk IDs
    processed_ids: set = set()
    if os.path.exists(output_path):
        print(f"[Embed] Found existing '{output_path}'. Resuming…")
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line)
                        if "chunk_id" in data:
                            processed_ids.add(data["chunk_id"])
                    except json.JSONDecodeError:
                        continue
        print(f"[Embed] {len(processed_ids)} chunks already embedded. Skipping those.")

    total_embedded = 0
    print(f"[Embed] Embedding chunks from '{input_path}' using {EMBEDDING_MODEL}…")

    with open(input_path, "r", encoding="utf-8") as infile, \
         open(output_path, "a", encoding="utf-8") as outfile:

        for line in infile:
            if not line.strip():
                continue

            chunk    = json.loads(line)
            chunk_id = chunk.get("chunk_id")

            if chunk_id in processed_ids:
                continue

            content = (
                f"Section: {chunk.get('section', '')}\n"
                f"Heading: {chunk.get('heading', '')}\n"
                f"Text: {chunk.get('text', '')}"
            )

            try:
                response = genai.embed_content(
                    model=EMBEDDING_MODEL,
                    content=content,
                    task_type="RETRIEVAL_DOCUMENT",
                )
                chunk["embedding"] = response["embedding"]
                json.dump(chunk, outfile)
                outfile.write("\n")
                outfile.flush()
                processed_ids.add(chunk_id)
                total_embedded += 1
                print(f"  [Embed] chunk_id={chunk_id} done  (total: {total_embedded})")
                time.sleep(0.3)   # gentle rate-limit buffer

            except Exception as e:
                print(f"  [Embed] ERROR on chunk_id={chunk_id}: {e}")
                print("  Script stopped. Re-run to resume from checkpoint.")
                break

    print(f"\n[Embed] Finished. {total_embedded} new chunks embedded → '{output_path}'")


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — UPLOAD TO QDRANT
# ══════════════════════════════════════════════════════════════════════════════

def _upsert_with_retry(client, collection_name: str, points: list, max_retries: int = 5):
    """Upsert a batch with exponential backoff retry on timeout/network errors."""
    for attempt in range(1, max_retries + 1):
        try:
            client.upsert(collection_name=collection_name, wait=True, points=points)
            return
        except Exception as e:
            err_str = str(e).lower()
            is_timeout = "timeout" in err_str or "timed out" in err_str or "writetimeout" in err_str
            if is_timeout and attempt < max_retries:
                wait = 2 ** attempt  # 2, 4, 8, 16, 32 seconds
                print(f"  [Upload] Timeout on attempt {attempt}/{max_retries}. Retrying in {wait}s…")
                time.sleep(wait)
            else:
                raise


def run_upload(embedded_path: str):
    """Upload embedded chunks to Qdrant, recreating the collection if needed."""
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct

    if not QDRANT_URL or not QDRANT_API_KEY:
        raise ValueError("QDRANT_URL and QDRANT_API_KEY must be set in .env")

    # Use a generous timeout to avoid WriteTimeout on large batches
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=120,          # 2 minutes per request
    )

    # Ensure collection exists with correct dimensions
    if client.collection_exists(COLLECTION_NAME):
        info = client.get_collection(COLLECTION_NAME)
        current_dim = info.config.params.vectors.size
        if current_dim != VECTOR_DIM:
            print(f"[Upload] Dimension mismatch ({current_dim} ≠ {VECTOR_DIM}). Deleting collection…")
            client.delete_collection(COLLECTION_NAME)

    if not client.collection_exists(COLLECTION_NAME):
        print(f"[Upload] Creating collection '{COLLECTION_NAME}' ({VECTOR_DIM}d, COSINE)…")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        print("[Upload] Collection created.")
    else:
        print(f"[Upload] Collection '{COLLECTION_NAME}' already exists. Appending…")

    # Stream JSONL and upload in batches
    batch     = []
    total_pts = 0

    print(f"[Upload] Reading '{embedded_path}'…")
    with open(embedded_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            chunk    = json.loads(line)
            chunk_id = chunk.get("chunk_id")
            vector   = chunk.get("embedding")

            if not vector:
                print(f"  [Upload] Warning: chunk_id={chunk_id} has no embedding — skipping.")
                continue

            payload  = {k: v for k, v in chunk.items() if k != "embedding"}
            point_id = chunk_id if isinstance(chunk_id, int) else idx

            batch.append(PointStruct(id=point_id, vector=vector, payload=payload))

            if len(batch) >= BATCH_SIZE:
                _upsert_with_retry(client, COLLECTION_NAME, batch)
                total_pts += len(batch)
                print(f"  [Upload] Upserted {total_pts} points so far…")
                batch = []

    if batch:
        _upsert_with_retry(client, COLLECTION_NAME, batch)
        total_pts += len(batch)

    print(f"\n[Upload] Done — {total_pts} points in Qdrant collection '{COLLECTION_NAME}'.") 


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Ford RAG Ingestion Pipeline")
    parser.add_argument(
        "--stage",
        choices=["parse", "chunk", "embed", "upload", "all"],
        default="all",
        help="Which stage(s) to run (default: all)",
    )
    parser.add_argument(
        "--pdf",
        default=PDF_PATH,
        help=f"Path to the PDF file (default: {PDF_PATH})",
    )
    args = parser.parse_args()

    stage = args.stage
    pdf   = args.pdf

    # ── PARSE ─────────────────────────────────────────────────────────────────
    if stage in ("parse", "all"):
        blocks = parse_pdf(pdf, page_range=PAGE_RANGE)

    # ── CHUNK ─────────────────────────────────────────────────────────────────
    if stage in ("chunk", "all"):
        if stage == "chunk":
            # Need to re-parse first when running chunk stand-alone
            blocks = parse_pdf(pdf, page_range=PAGE_RANGE)
        run_chunk(blocks, CHUNKS_FILE)

    # ── EMBED ─────────────────────────────────────────────────────────────────
    if stage in ("embed", "all"):
        if not os.path.exists(CHUNKS_FILE):
            raise FileNotFoundError(
                f"'{CHUNKS_FILE}' not found. Run --stage chunk first."
            )
        run_embed(CHUNKS_FILE, EMBEDDED_FILE)

    # ── UPLOAD ────────────────────────────────────────────────────────────────
    if stage in ("upload", "all"):
        if not os.path.exists(EMBEDDED_FILE):
            raise FileNotFoundError(
                f"'{EMBEDDED_FILE}' not found. Run --stage embed first."
            )
        run_upload(EMBEDDED_FILE)

    print("\n✅ Ingestion pipeline complete.")


if __name__ == "__main__":
    main()
