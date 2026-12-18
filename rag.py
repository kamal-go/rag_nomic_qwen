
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

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen2.5:1.5b"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "nomic-embed-text"
)

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")


# 2. Initialize project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, CHROMA_PATH)


# 3. Initialize Ollama
ollama_client = ollama.Client(
    host=OLLAMA_BASE_URL
)


# 4. Initialize ChromaDB
chroma_client = chromadb.PersistentClient(
    path=DATABASE_PATH
)

collection = chroma_client.get_or_create_collection(
    name="company_knowledge"
)


# 5. Generate question embedding
def create_query_embedding(question):

    response = ollama_client.embed(
        model=EMBEDDING_MODEL,
        input=f"search_query: {question}"
    )

    return response["embeddings"][0]


# 6. Retrieve relevant documents
def retrieve_documents(question, number_of_results=3):

    query_embedding = create_query_embedding(question)

    total_documents = collection.count()

    if total_documents == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(number_of_results, total_documents),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        retrieved.append({
            "text": document,
            "metadata": metadata,
            "distance": distance
        })

    return retrieved


# 7. Generate answer using Qwen

def generate_answer(question, retrieved_documents):

    context_text = "\n\n".join(
        item["text"] for item in retrieved_documents
    )

    prompt = f"""
You are a company information assistant.

Answer the user's question using only the provided context.

Instructions:
1. Read all the provided context carefully.
2. Identify every piece of information relevant to the question.
3. Do not ignore relevant information.
4. If the user asks when they can contact the company,
   include the working days and working hours.
5. If the user asks how to contact the company,
   include the email address and phone number.
6. If both are relevant, include both.
7. Never invent information.
8. If the information is unavailable, say so clearly.
9. Avoid repeating the same information.
10. Give a concise, natural answer.
11. Organize related information together.

Context:
{context_text}

User Question:
{question}

Answer:
"""

    response = ollama_client.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        options={
            "temperature": 0
        }
    )

    return response["message"]["content"]



# 8. Complete RAG function
def ask_question(question):

    retrieved_documents = retrieve_documents(question)

    if not retrieved_documents:
        return "No documents are available in the knowledge base."

    print("\n--- Retrieved Context ---")

    for index, item in enumerate(retrieved_documents, start=1):

        print(f"\nChunk {index}:")
        print(item["text"])
        print("Distance:", item["distance"])

    answer = generate_answer(
        question,
        retrieved_documents
    )

    return answer


# 9. Run chatbot in terminal
if __name__ == "__main__":

    print("Company RAG Chatbot")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nAsk a question: ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        answer = ask_question(question)

        print("\nAnswer:", answer)
