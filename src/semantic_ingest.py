"""Create semantic chunks from every document returned by ``load_documents``.

Run from the SentinelRAG project root:
    python src/semantic_ingest.py

This keeps the existing output filename so the current index_pro.py can read it.
"""

# 1. Import libraries
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from ollama import Client

from ingest import load_documents
from schemas import Chunks


# 2. Configuration
MODEL_NAME = "llama3.2:latest"
KNOWLEDGE_BASE = "data/knowledge_base"
OUTPUT_PATH = Path("data/semantic_chunks_preview.json")
REPORT_PATH = Path("data/semantic_ingest_report.json")

# Large text files are split at paragraph/sentence boundaries so we do not
# send an entire book or very large Markdown file to the local model at once.
MAX_SEGMENT_CHARS = 6_000
OLLAMA_TIMEOUT_SECONDS = 180

# Client-level timeout applies to the HTTP request made to the local Ollama
# server. This prevents a request from hanging forever.
ollama_client = Client(timeout=OLLAMA_TIMEOUT_SECONDS)


# 3. System prompt for the semantic chunking model
SYSTEM_PROMPT = """
You are a professional semantic document chunking engine.

Divide the provided source text into meaningful topic-based chunks.

STRICT RULES:
1. Understand the source before creating chunks.
2. Group related information together.
3. Create a separate chunk when the topic changes.
4. Generate a meaningful, concise headline.
5. Generate an accurate, short summary.
6. original_text must contain only text copied from the supplied source.
7. Copy complete original sentences; do not rewrite them.
8. Do not invent information.
9. Do not summarize inside original_text.
10. Preserve the source sentence order.
11. Avoid unnecessarily small chunks, but do not merge unrelated topics.
12. Return only the required JSON structure.

IMPORTANT:
Each original_text must be a continuous excerpt from the supplied source text.
""".strip()


# 4. Normalize whitespace for source-verification comparisons

def normalize_text(text: str) -> str:
    """Collapse repeated spaces/newlines without changing the actual words."""
    return re.sub(r"\s+", " ", text).strip()


# 5. Split large documents into manageable, source-preserving segments

def split_text_into_segments(text: str, max_chars: int = MAX_SEGMENT_CHARS) -> list[str]:
    """Split long text at paragraph or sentence boundaries where possible.

    Short documents are returned as a single segment. For a very long
    paragraph, sentence boundaries are used. Only as a last resort is a
    single oversized sentence split at the character limit.
    """
    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    if len(cleaned_text) <= max_chars:
        return [cleaned_text]

    # First try paragraph boundaries. Keep paragraphs intact where possible.
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", cleaned_text) if part.strip()]
    segments: list[str] = []
    current_parts: list[str] = []
    current_length = 0

    def flush_current() -> None:
        nonlocal current_parts, current_length
        if current_parts:
            segments.append("\n\n".join(current_parts))
            current_parts = []
            current_length = 0

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            flush_current()

            # Split an oversized paragraph at sentence boundaries.
            sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", paragraph) if part.strip()]
            sentence_parts: list[str] = []
            sentence_length = 0

            for sentence in sentences:
                # If even one sentence is too large, split it into character windows.
                if len(sentence) > max_chars:
                    if sentence_parts:
                        segments.append(" ".join(sentence_parts))
                        sentence_parts = []
                        sentence_length = 0
                    for start in range(0, len(sentence), max_chars):
                        piece = sentence[start : start + max_chars].strip()
                        if piece:
                            segments.append(piece)
                    continue

                additional_length = len(sentence) + (1 if sentence_parts else 0)
                if sentence_length + additional_length > max_chars:
                    segments.append(" ".join(sentence_parts))
                    sentence_parts = [sentence]
                    sentence_length = len(sentence)
                else:
                    sentence_parts.append(sentence)
                    sentence_length += additional_length

            if sentence_parts:
                segments.append(" ".join(sentence_parts))
            continue

        additional_length = len(paragraph) + (2 if current_parts else 0)
        if current_length + additional_length > max_chars:
            flush_current()

        current_parts.append(paragraph)
        current_length += len(paragraph) + (2 if len(current_parts) > 1 else 0)

    flush_current()
    return [segment for segment in segments if segment.strip()]


# 6. Generate and validate semantic chunks for one document segment

def generate_semantic_chunks(document: dict[str, Any], segment_text: str, segment_index: int) -> tuple[list[dict], int]:
    """Call Ollama and return only chunks that can be verified in the source."""
    metadata = dict(document.get("metadata", {}))
    source_name = metadata.get("source", "unknown source")

    print(
        f"\nProcessing: {source_name}"
        f" | Page: {metadata.get('page', 'N/A')}"
        f" | Segment: {segment_index}"
        f" | Characters: {len(segment_text)}"
    )

    user_prompt = f"""
Analyze the following source text and divide it into meaningful semantic chunks.

For every chunk provide:
- headline
- summary
- original_text

The original_text must be copied continuously from the source.
Do not include invented, rewritten, or summarized content in original_text.

SOURCE TEXT:
{segment_text}
""".strip()

    # Request structured JSON using the Pydantic schema from schemas.py.
    response = ollama_client.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        format=Chunks.model_json_schema(),
        options={"temperature": 0},
    )

    parsed_chunks = Chunks.model_validate_json(response.message.content)
    normalized_source = normalize_text(segment_text)

    valid_chunks: list[dict] = []
    rejected_chunks = 0

    for chunk_index, chunk in enumerate(parsed_chunks.chunks, start=1):
        original_text = chunk.original_text.strip()
        normalized_chunk = normalize_text(original_text)

        # This confirms that the model copied the chunk from this exact segment.
        is_valid = bool(normalized_chunk) and normalized_chunk in normalized_source

        print(f"  Chunk {chunk_index}: {chunk.headline}")
        print(f"  Source verification: {is_valid}")

        if not is_valid:
            print("  Rejected: original_text was not found in the supplied source segment.")
            rejected_chunks += 1
            continue

        chunk_metadata = metadata.copy()
        chunk_metadata["segment_index"] = segment_index
        chunk_metadata["chunk_index"] = len(valid_chunks)

        valid_chunks.append(
            {
                "text": original_text,
                "headline": chunk.headline.strip(),
                "summary": chunk.summary.strip(),
                "metadata": chunk_metadata,
            }
        )

    print(
        f"  Segment result: {len(parsed_chunks.chunks)} generated, "
        f"{len(valid_chunks)} valid, {rejected_chunks} rejected"
    )
    return valid_chunks, rejected_chunks


# 7. Main execution: process every loaded document (all PDF pages + TXT/MD files)

def main() -> None:
    started_at = time.perf_counter()

    knowledge_base_path = Path(KNOWLEDGE_BASE)
    if not knowledge_base_path.exists():
        raise FileNotFoundError(
            f"Knowledge base folder not found: {knowledge_base_path.resolve()}"
        )

    print("Loading all supported files from:", knowledge_base_path.resolve())
    documents = load_documents(KNOWLEDGE_BASE)
    print("Documents/pages returned by load_documents:", len(documents))

    all_semantic_chunks: list[dict] = []
    failed_segments: list[dict] = []
    seen_chunk_hashes: set[str] = set()

    total_segments = 0
    successful_segments = 0
    rejected_total = 0
    skipped_empty_documents = 0

    for document_number, document in enumerate(documents, start=1):
        source_text = str(document.get("text", ""))
        metadata = dict(document.get("metadata", {}))
        source_name = metadata.get("source", f"document_{document_number}")
        doc_type = metadata.get("doc_type", "unknown")

        if not source_text.strip():
            skipped_empty_documents += 1
            print(f"\nSkipping empty document: {source_name}")
            continue

        segments = split_text_into_segments(source_text)
        print(
            f"\nDocument {document_number}/{len(documents)}: {source_name}"
            f" | Type: {doc_type} | Segments: {len(segments)}"
        )

        for segment_index, segment_text in enumerate(segments, start=1):
            total_segments += 1
            try:
                chunks, rejected = generate_semantic_chunks(
                    document=document,
                    segment_text=segment_text,
                    segment_index=segment_index,
                )
                rejected_total += rejected
                successful_segments += 1

                # Remove exact duplicate chunks, while retaining their original
                # source metadata on the first occurrence.
                for chunk in chunks:
                    dedupe_text = normalize_text(chunk["text"]).lower()
                    # Keep identical text from different files/pages because
                    # each occurrence can be a separate valid citation source.
                    source_identity = "|".join(
                        [
                            str(chunk["metadata"].get("source", "")),
                            str(chunk["metadata"].get("page", "")),
                            dedupe_text,
                        ]
                    )
                    dedupe_key = hashlib.sha256(source_identity.encode("utf-8")).hexdigest()
                    if dedupe_key in seen_chunk_hashes:
                        continue
                    seen_chunk_hashes.add(dedupe_key)
                    all_semantic_chunks.append(chunk)

            except Exception as error:
                # Keep going so one problematic PDF page/file does not stop
                # ingestion of the remaining knowledge base.
                failure = {
                    "source": source_name,
                    "page": metadata.get("page"),
                    "segment_index": segment_index,
                    "error": f"{type(error).__name__}: {error}",
                }
                failed_segments.append(failure)
                print("  ERROR: segment failed:", failure["error"])

    # 8. Save semantic chunks in the same format/path used by the current index_pro.py
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(all_semantic_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    elapsed_seconds = round(time.perf_counter() - started_at, 2)
    report = {
        "model": MODEL_NAME,
        "knowledge_base": str(knowledge_base_path),
        "documents_or_pdf_pages_loaded": len(documents),
        "segments_attempted": total_segments,
        "segments_successful": successful_segments,
        "segments_failed": len(failed_segments),
        "empty_documents_skipped": skipped_empty_documents,
        "valid_semantic_chunks": len(all_semantic_chunks),
        "rejected_chunks": rejected_total,
        "elapsed_seconds": elapsed_seconds,
        "output_file": str(OUTPUT_PATH),
        "failures": failed_segments,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========================================")
    print("FULL SEMANTIC INGESTION REPORT")
    print("========================================")
    print("Documents / PDF pages loaded:", len(documents))
    print("Segments attempted:", total_segments)
    print("Successful segments:", successful_segments)
    print("Failed segments:", len(failed_segments))
    print("Empty documents skipped:", skipped_empty_documents)
    print("Valid semantic chunks:", len(all_semantic_chunks))
    print("Rejected chunks:", rejected_total)
    print("Elapsed seconds:", elapsed_seconds)
    print("Semantic chunks saved:", OUTPUT_PATH)
    print("Ingestion report saved:", REPORT_PATH)

    if failed_segments:
        print("\nWARNING: Some segments failed. Review the failures in:", REPORT_PATH)
    else:
        print("\nAll loaded documents/pages were processed successfully.")


if __name__ == "__main__":
    main()
