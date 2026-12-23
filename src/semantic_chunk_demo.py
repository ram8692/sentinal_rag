# 1. Import required libraries

import json

from ollama import chat
from schemas import SemanticGroups


# 2. Original source document

SOURCE_TEXT = """
Java supports Object Oriented Programming.

Object Oriented Programming uses classes and objects.

A class acts as a blueprint for creating objects.

Objects contain data and methods.

Inheritance allows one class to reuse the properties
and methods of another class.
"""


# 3. Divide document into paragraphs

paragraphs = [
    paragraph.strip()
    for paragraph in SOURCE_TEXT.split("\n\n")
    if paragraph.strip()
]


# 4. Attach an ID to every paragraph

indexed_paragraphs = [
    {
        "id": index,
        "text": paragraph
    }
    for index, paragraph in enumerate(paragraphs)
]


# 5. Convert paragraphs into JSON

paragraph_data = json.dumps(
    indexed_paragraphs,
    ensure_ascii=False
)


# 6. Create Llama instruction

SYSTEM_PROMPT = """
You are a professional document semantic chunking engine.

Your job is to divide documents into meaningful,
small, topic-based semantic chunks.

STRICT RULES:

1. Understand the meaning of every paragraph.

2. Group paragraphs that discuss the same concept.

3. Each semantic group must contain
   a maximum of 2 paragraphs.

4. Each semantic group must contain
   at least 1 paragraph.

5. Never put more than 2 paragraph IDs
   inside a single group.

6. Create a new group when the topic changes.

7. Keep paragraph IDs consecutive.

8. Preserve the original paragraph order.

9. Every paragraph ID must be used exactly once.

10. Never skip a paragraph.

11. Never duplicate a paragraph ID.

12. Generate a meaningful headline.

13. Generate a short and accurate summary.

14. Do not invent information.

15. Do not rewrite original paragraph text.

16. Return only the JSON structure
    required by the provided schema.

IMPORTANT:

Following the maximum paragraph limit is mandatory.

If you are unsure whether paragraphs belong together,
prefer creating separate smaller groups.
"""
USER_PROMPT = f"""
TASK:

Analyze the following document paragraphs.

Group them into meaningful semantic chunks.

For this document:

- Use approximately 3 semantic groups.
- Never exceed 2 paragraphs per group.
- Keep related concepts together.
- Separate different concepts.
- Every paragraph must be included exactly once.

Return these fields for each group:

1. headline
2. summary
3. paragraph_ids

Do not return original paragraph text.
Python will extract the original text using paragraph IDs.

DOCUMENT PARAGRAPHS:

{paragraph_data}
"""

# 7. Send request to Ollama

print("Sending paragraphs to Llama 3.2...")

print("Sending paragraphs to Llama 3.2...")

response = chat(

    model="llama3.2:latest",

    messages=[

        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },

        {
            "role": "user",
            "content": USER_PROMPT
        }

    ],

    format=SemanticGroups.model_json_schema(),

    options={
        "temperature": 0
    }
)

# 8. Extract response

raw_response = response.message.content


# 9. Validate response using Pydantic

parsed_groups = SemanticGroups.model_validate_json(
    raw_response
)


# 10. Collect paragraph IDs

actual_ids = [
    paragraph_id
    for group in parsed_groups.groups
    for paragraph_id in group.paragraph_ids
]


# 11. Verify all paragraphs are used exactly once



expected_ids = list(range(len(paragraphs)))

if actual_ids != expected_ids:

    raise ValueError(
        f"Invalid paragraph grouping. Expected {expected_ids}, got {actual_ids}"
    )

# 12. Verify maximum group size

for group in parsed_groups.groups:

    if len(group.paragraph_ids) > 2:

        raise ValueError(
            "Chunk contains more than 2 paragraphs!"
        )

# 12. Build final semantic chunks using original text

final_chunks = []

for group in parsed_groups.groups:

    original_text = "\n\n".join(
        paragraphs[paragraph_id]
        for paragraph_id in group.paragraph_ids
    )

    final_chunks.append({

        "headline": group.headline,

        "summary": group.summary,

        "original_text": original_text,

        "paragraph_ids": group.paragraph_ids

    })


# 13. Display results

print("\nSemantic chunking completed!")

print("\nTotal paragraphs:", len(paragraphs))

print("Total semantic chunks:", len(final_chunks))


for index, chunk in enumerate(final_chunks, start=1):

    print(f"\nChunk {index}")

    print("Headline:", chunk["headline"])

    print("Summary:", chunk["summary"])

    print("Paragraph IDs:", chunk["paragraph_ids"])

    print("Original Text:", chunk["original_text"])

    print(
        "Exact text found in source:",
        chunk["original_text"] in SOURCE_TEXT
    )


# 14. Final verification

all_exact = all(
    chunk["original_text"] in SOURCE_TEXT
    for chunk in final_chunks
)

print("\nAll original text preserved:", all_exact)