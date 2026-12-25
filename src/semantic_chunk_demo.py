# 1. Import required libraries

from ollama import chat
from schemas import Chunks


# 2. Original document

SOURCE_TEXT = """
Java supports Object Oriented Programming.

Object Oriented Programming uses classes and objects.

A class acts as a blueprint for creating objects.

Objects contain data and methods.

Inheritance allows one class to reuse the properties
and methods of another class.
"""


# 3. System Prompt

SYSTEM_PROMPT = """
You are a professional document semantic chunking engine.

Your task is to divide documents into meaningful
topic-based semantic chunks.

STRICT RULES:

1. Understand the meaning of the complete document.

2. Group related information together.

3. Create separate chunks when the topic changes.

4. Do not put the entire document into one chunk
   unless it genuinely represents one inseparable topic.

5. Avoid creating unnecessarily small chunks.

6. Every chunk must have a meaningful headline.

7. Every chunk must have a short and accurate summary.

8. original_text must contain the corresponding
   original content from the source document.

9. Do not invent information.

10. Do not intentionally omit important information.

11. Preserve the original wording as closely as possible.

12. Return only the JSON structure defined by the schema.
"""


# 4. User Prompt

USER_PROMPT = f"""
Analyze the following document.

Divide it into meaningful semantic chunks.

For each chunk provide:

- headline
- summary
- original_text

Keep related concepts together.

For this short document, aim for approximately
3 to 5 meaningful chunks.

DOCUMENT:

{SOURCE_TEXT}
"""


# 5. Send request to Llama

print("Sending document to Llama 3.2...")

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

    format=Chunks.model_json_schema(),

    options={
        "temperature": 0
    }
)


# 6. Extract response

raw_response = response.message.content


# 7. Validate response using Pydantic

parsed_chunks = Chunks.model_validate_json(raw_response)


# 8. Function to normalize whitespace

def normalize_text(text):

    return " ".join(text.split())


# 9. Display semantic chunks

print("\nSemantic chunking completed!")

print("\nTotal chunks:", len(parsed_chunks.chunks))


for index, chunk in enumerate(parsed_chunks.chunks, start=1):

    print(f"\nChunk {index}")

    print("Headline:", chunk.headline)

    print("Summary:", chunk.summary)

    print("Original Text:", chunk.original_text)

    # Ignore line breaks and extra spaces during comparison

    original = normalize_text(SOURCE_TEXT)

    generated = normalize_text(chunk.original_text)

    print(
        "Content preserved:",
        generated in original
    )


# 10. Final result

print("\nAll chunks processed successfully!")