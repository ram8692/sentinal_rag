# 1. Import Ollama chat function
from ollama import chat

# 2. Import our Pydantic schema
from schemas import Chunks


# 3. Select source text
SOURCE_TEXT = """
Java supports Object Oriented Programming.

Object Oriented Programming uses classes and objects.

A class acts as a blueprint for creating objects.

Objects contain data and methods.

Inheritance allows one class to reuse the properties
and methods of another class.
"""


# 4. Create instruction for Llama
prompt = f"""
You are a document semantic chunking assistant.

Divide the following text into meaningful topic-based chunks.

Rules:
1. Group related information together.
2. Give every chunk a meaningful headline.
3. Write a short summary.
4. Preserve original_text exactly as it appears in SOURCE_TEXT.
5. Do not invent information.
6. Return the result in the required JSON structure.

SOURCE_TEXT:
{SOURCE_TEXT}
"""


# 5. Send request to Llama
print("Sending request to Llama 3.2...")

response = chat(
    model="llama3.2:latest",

    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],

    format=Chunks.model_json_schema(),

    options={
        "temperature": 0
    }
)


# 6. Extract AI response
raw_response = response.message.content


# 7. Validate AI response using Pydantic
parsed_chunks = Chunks.model_validate_json(raw_response)


# 8. Display results
print("\nSemantic chunks generated successfully!")

print("\nTotal chunks:", len(parsed_chunks.chunks))


for index, chunk in enumerate(parsed_chunks.chunks, start=1):

    print(f"\nChunk {index}")

    print("Headline:", chunk.headline)

    print("Summary:", chunk.summary)

    print("Original Text:", chunk.original_text)

    print(
        "Exact text found in source:",
        chunk.original_text in SOURCE_TEXT
    )