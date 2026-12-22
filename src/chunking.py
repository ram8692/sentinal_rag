# import document loader
from ingest import load_documents

#chunk configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

#CREATE CHUNKING FUNCTION
def create_chunks(documents):
    all_chunks = []

    #process every documents
    for document in documents:

        text = document["text"]
        metadata = document["metadata"]

        #starting position
        start = 0

        #chunk numbering 
        chunk_index = 0

        #continue until complete text is processed
        while start < len(text):

            #calculate enging position
            end = start + CHUNK_SIZE

            #extract text for current chunk
            chunk_text = text[start:end].strip()

            #ignore empty chunks

            if chunk_text:

                # 11. Copy original metadata
                chunk_metadata = metadata.copy()

                # 12. Add chunk information
                chunk_metadata["chunk_index"] = chunk_index
                chunk_metadata["chunk_start"] = start
                chunk_metadata["chunk_end"] = min(end, len(text))

                # 13. Store chunk and metadata
                all_chunks.append({
                    "text": chunk_text,
                    "metadata": chunk_metadata
                })

            # 14. Move forward with overlap
            start = end - CHUNK_OVERLAP

            # 15. Update chunk number
            chunk_index += 1

    return all_chunks

# 16. Run this file directly
if __name__ == "__main__":

    documents = load_documents("data/knowledge_base")

    chunks = create_chunks(documents)

    print("\nTotal documents:", len(documents))
    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks[:5], start=1):

        print(f"\nChunk {index}")
        print("Source:", chunk["metadata"]["source"])
        print("Chunk index:", chunk["metadata"]["chunk_index"])
        print("Content:", chunk["text"][:200])
        print("Characters:", len(chunk["text"]))