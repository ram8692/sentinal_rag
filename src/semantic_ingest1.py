# 1. Import libraries

import re
import json
from ollama import chat
from ingest import load_documents
from schemas import Chunks

from pathlib import Path

# 2. Configuration

MODEL_NAME = "llama3.2:latest"

KNOWLEDGE_BASE = "data/knowledge_base"


# 3. System Prompt

SYSTEM_PROMPT = """
You are a professional semantic document chunking engine.

Your task is to divide the provided document into
meaningful topic-based chunks.

STRICT RULES:

1. Understand the document.
2. Group related information together.
3. Create separate chunks when topics change.
4. Generate a meaningful headline.
5. Generate an accurate short summary.
6. original_text must contain actual source text.
7. Copy original sentences instead of rewriting them.
8. Do not invent information.
9. Do not summarize inside original_text.
10. Preserve the original sentence order.
11. Avoid unnecessarily small chunks.
12. Return only the required JSON structure.

IMPORTANT:

Each original_text must be a continuous excerpt
from the provided source document.
"""


# 4. Normalize whitespace

def normalize_text(text):

    return re.sub(r"\s+", " ", text).strip()


# 5. Generate semantic chunks

def generate_semantic_chunks(document):

    source_text = document["text"]

    metadata = document["metadata"]

    print(
        f"\nProcessing: {metadata['source']} "
        f"| Page: {metadata.get('page', 'N/A')}"
    )


    # 6. User prompt

    user_prompt = f"""
Analyze the following source document.

Divide it into meaningful semantic chunks.

For every chunk provide:

- headline
- summary
- original_text

The original_text must be copied from the source.

Do not include invented or rewritten content.

SOURCE DOCUMENT:

{source_text}
"""


    # 7. Call Llama

    response = chat(

        model=MODEL_NAME,

        messages=[

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",
                "content": user_prompt
            }

        ],

        format=Chunks.model_json_schema(),

        options={
            "temperature": 0
        }

    )


    # 8. Extract response

    raw_response = response.message.content


    # 9. Validate JSON

    parsed_chunks = Chunks.model_validate_json(raw_response)


    # 10. Normalize original source

    normalized_source = normalize_text(source_text)


    # 11. Validate every chunk independently

    valid_chunks = []

    rejected_chunks = 0

    for index, chunk in enumerate(
        parsed_chunks.chunks,
        start=1
    ):

        normalized_chunk = normalize_text(
            chunk.original_text
        )

        is_valid = (
            bool(normalized_chunk)
            and normalized_chunk in normalized_source
        )

        print(f"\nChunk {index}")

        print("Headline:", chunk.headline)

        print("Source verification:", is_valid)

        if not is_valid:

            print("Rejected: Original text not found in source.")

            rejected_chunks += 1

            continue


        # 12. Preserve original metadata

        chunk_metadata = metadata.copy()

        chunk_metadata["chunk_index"] = len(valid_chunks)


        # 13. Store verified chunk

        valid_chunks.append({

            "text": chunk.original_text,

            "headline": chunk.headline,

            "summary": chunk.summary,

            "metadata": chunk_metadata

        })


    # 14. Generate validation report

    print("\nValidation Report")

    print("Generated chunks:", len(parsed_chunks.chunks))

    print("Valid chunks:", len(valid_chunks))

    print("Rejected chunks:", rejected_chunks)


    page_passed = len(valid_chunks) > 0


    return valid_chunks, page_passed


# 15. Main execution

if __name__ == "__main__":

    documents = load_documents(KNOWLEDGE_BASE)


    # Select first 3 PDF pages

    pdf_documents = [

        document

        for document in documents

        if document["metadata"]["doc_type"] == "pdf"

    ][:3]


    print("\nTotal PDF pages selected:", len(pdf_documents))


    all_semantic_chunks = []

    successful_pages = 0


    for document in pdf_documents:

        chunks, page_passed = generate_semantic_chunks(
            document
        )


        if page_passed:

            successful_pages += 1

            all_semantic_chunks.extend(chunks)


    # 16. Final report

    print("\n================================")

    print("SEMANTIC CHUNKING REPORT")

    print("================================")

    print("Pages processed:", len(pdf_documents))

    print("Successful pages:", successful_pages)

    print("Valid semantic chunks:", len(all_semantic_chunks))

    # Save semantic chunks for future processing

    output_path = Path("data/semantic_chunks_preview.json")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(
            all_semantic_chunks,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nSemantic chunks saved:", output_path)



    # 17. Display verified chunks

    for index, chunk in enumerate(
        all_semantic_chunks,
        start=1
    ):

        

        print(f"\nChunk {index}")

        print("Headline:", chunk["headline"])

        print("Summary:", chunk["summary"])

        print("Source:", chunk["metadata"]["source"])

        print("Page:", chunk["metadata"].get("page"))

        print("Content:", chunk["text"][:200])