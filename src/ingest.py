# 1. Import required libraries
from pathlib import Path
from pypdf import PdfReader


# 2. Supported file formats
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


# 3. Create document loading function
def load_documents(knowledge_base_dir):

    # 4. Convert folder path into a Path object
    folder = Path(knowledge_base_dir)

    # 5. Check whether folder exists
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    # 6. Store extracted documents here
    loaded_documents = []

    # 7. Find all files inside the knowledge base
    for file_path in sorted(folder.rglob("*")):

        # 8. Ignore folders
        if not file_path.is_file():
            continue

        # 9. Identify file extension
        extension = file_path.suffix.lower()

        # 10. Ignore unsupported files
        if extension not in SUPPORTED_EXTENSIONS:
            continue

        print(f"Reading: {file_path.name}")

        # 11. Read PDF files
        if extension == ".pdf":

            pdf_reader = PdfReader(str(file_path))

            for page_number, page in enumerate(pdf_reader.pages, start=1):

                text = page.extract_text() or ""

                text = text.strip()

                if not text:
                    continue

                loaded_documents.append({
                    "text": text,
                    "metadata": {
                        "source": file_path.name,
                        "doc_type": "pdf",
                        "page": page_number
                    }
                })

        # 12. Read TXT and Markdown files
        else:

            text = file_path.read_text(
                encoding="utf-8",
                errors="replace"
            )

            text = text.strip()

            if not text:
                continue

            loaded_documents.append({
                "text": text,
                "metadata": {
                    "source": file_path.name,
                    "doc_type": extension.replace(".", "")
                }
            })

    # 13. Return all extracted documents
    return loaded_documents


# 14. Execute function when this file runs directly
if __name__ == "__main__":

    documents = load_documents("data/knowledge_base")

    print("\nTotal extracted documents:", len(documents))

    for index, document in enumerate(documents, start=1):

        print(f"\nDocument {index}")

        print("Source:", document["metadata"]["source"])

        print("Type:", document["metadata"]["doc_type"])

        print("Content:", document["text"][:200])