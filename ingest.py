
import os
import chromadb
import ollama

from dotenv import load_dotenv


# 1. Load environment variables
load_dotenv()

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "nomic-embed-text"
)

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")


# 2. Define project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DOCUMENT_PATH = os.path.join(
    BASE_DIR,
    "documents",
    "company.txt"
)

DATABASE_PATH = os.path.join(BASE_DIR, CHROMA_PATH)


# 3. Initialize Ollama client
ollama_client = ollama.Client(host=OLLAMA_BASE_URL)


# 4. Initialize ChromaDB
chroma_client = chromadb.PersistentClient(
    path=DATABASE_PATH
)

collection = chroma_client.get_or_create_collection(
    name="company_knowledge"
)


# 5. Read the document
def read_document(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    return text


# 6. Split document into chunks
def split_into_chunks(text, chunk_size=500, overlap=50):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# 7. Generate embeddings using Nomic
def generate_embeddings(chunks):

    prefixed_chunks = [
        f"search_document: {chunk}"
        for chunk in chunks
    ]

    response = ollama_client.embed(
        model=EMBEDDING_MODEL,
        input=prefixed_chunks
    )

    return response["embeddings"]


# 8. Store chunks and embeddings in ChromaDB
def store_in_chromadb(chunks, embeddings):

    # Remove older chunks from this source before re-ingesting
    collection.delete(
        where={"source": "company.txt"}
    )

    ids = [
        f"company_{index}"
        for index in range(len(chunks))
    ]

    metadatas = [
        {
            "source": "company.txt",
            "chunk_number": index
        }
        for index in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )


# 9. Main ingestion process
def main():

    if not os.path.exists(DOCUMENT_PATH):
        raise FileNotFoundError(
            f"Document not found: {DOCUMENT_PATH}"
        )

    print("Reading document...")

    document = read_document(DOCUMENT_PATH)

    print("Splitting document into chunks...")

    chunks = split_into_chunks(document)

    print(f"Total chunks created: {len(chunks)}")

    print("Generating embeddings...")

    embeddings = generate_embeddings(chunks)

    print("Storing data in ChromaDB...")

    store_in_chromadb(chunks, embeddings)

    print("Ingestion completed successfully!")

    print(f"Total stored documents: {collection.count()}")


if __name__ == "__main__":
    main()
