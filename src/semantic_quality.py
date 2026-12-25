# 1. Import libraries

import json
import re

from pathlib import Path
from collections import defaultdict

from ingest import load_documents


# 2. Normalize text

def normalize_text(text):

    return re.sub(r"\s+", " ", text).strip()


# 3. Calculate coverage from matched text ranges

def calculate_coverage(source_text, chunks):

    source = normalize_text(source_text)

    ranges = []

    for chunk in chunks:

        chunk_text = normalize_text(chunk["text"])

        start = source.find(chunk_text)

        if start == -1:
            continue

        end = start + len(chunk_text)

        ranges.append((start, end))


    # Sort ranges by starting position

    ranges.sort()

    merged_ranges = []

    for start, end in ranges:

        if not merged_ranges or start > merged_ranges[-1][1]:

            merged_ranges.append([start, end])

        else:

            merged_ranges[-1][1] = max(
                merged_ranges[-1][1],
                end
            )


    covered_chars = sum(

        end - start

        for start, end in merged_ranges

    )

    if not source:

        return 0

    return round(
        covered_chars / len(source) * 100,
        2
    )


# 4. Main quality analysis

def analyze_quality(chunks, documents):

    source_lookup = {}

    for document in documents:

        metadata = document["metadata"]

        key = (
            metadata.get("source"),
            metadata.get("page")
        )

        source_lookup[key] = document["text"]


    grouped_chunks = defaultdict(list)

    for chunk in chunks:

        metadata = chunk["metadata"]

        key = (
            metadata.get("source"),
            metadata.get("page")
        )

        grouped_chunks[key].append(chunk)


    print("\nSEMANTIC CHUNK QUALITY REPORT")

    print("=" * 45)

    print("Total chunks:", len(chunks))


    # 5. Check individual chunks

    valid_chunks = 0

    duplicate_chunks = 0

    short_chunks = 0

    seen_chunks = set()

    chunk_sizes = []


    for chunk in chunks:

        text = normalize_text(chunk["text"])

        metadata = chunk["metadata"]

        source = metadata.get("source")

        page = metadata.get("page")

        original_text = normalize_text(

            source_lookup.get(
                (source, page),
                ""
            )

        )

        # Verify chunk exists in original page

        if text and text in original_text:

            valid_chunks += 1


        # Check duplicate chunks

        if text in seen_chunks:

            duplicate_chunks += 1

        seen_chunks.add(text)


        # Calculate chunk size

        size = len(text)

        chunk_sizes.append(size)


        # Identify small chunks

        if size < 100:

            short_chunks += 1


    # 6. Print overall statistics

    print("\nOVERALL STATISTICS")

    print("-" * 45)

    print("Source verified:", valid_chunks)

    print("Invalid chunks:", len(chunks) - valid_chunks)

    print("Duplicate chunks:", duplicate_chunks)

    print("Small chunks (<100 chars):", short_chunks)

    print(
        "Average chunk size:",
        round(sum(chunk_sizes) / len(chunk_sizes), 2)
        if chunk_sizes else 0
    )

    print("Smallest chunk:", min(chunk_sizes, default=0))

    print("Largest chunk:", max(chunk_sizes, default=0))


    # 7. Page-wise analysis

    print("\nPAGE-WISE ANALYSIS")

    print("-" * 45)

    for key, page_chunks in grouped_chunks.items():

        source_text = source_lookup.get(key, "")

        coverage = calculate_coverage(
            source_text,
            page_chunks
        )

        sizes = [
            len(normalize_text(chunk["text"]))
            for chunk in page_chunks
        ]

        print(f"\nSource: {key[0]}")

        print("Page:", key[1])

        print("Chunks:", len(page_chunks))

        print("Coverage:", f"{coverage}%")

        print("Average size:", round(sum(sizes) / len(sizes), 2))

        print(
            "Small chunks:",
            sum(1 for size in sizes if size < 100)
        )

    # 8. Inspect small chunks

    print("\nSMALL CHUNK INSPECTOR")

    print("=" * 45)

    for key, page_chunks in grouped_chunks.items():

        for chunk in page_chunks:

            text = normalize_text(chunk["text"])

            if len(text) < 100:

                print("\nPage:", key[1])

                print("Headline:", chunk["headline"])

                print("Characters:", len(text))

                print("Content:", text)


# 8. Execute quality analysis

if __name__ == "__main__":

    json_path = Path(
        "data/semantic_chunks_preview.json"
    )

    if not json_path.exists():

        raise FileNotFoundError(
            "Semantic chunks JSON file not found."
        )


    # Read saved semantic chunks

    chunks = json.loads(

        json_path.read_text(
            encoding="utf-8"
        )

    )


    # Read original documents

    documents = load_documents(
        "data/knowledge_base"
    )


    # Run evaluation

    analyze_quality(
        chunks,
        documents
    )