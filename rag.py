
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


# 2. Initialize paths and clients
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, CHROMA_PATH)

ollama_client = ollama.Client(host=OLLAMA_BASE_URL)

chroma_client = chromadb.PersistentClient(
    path=DATABASE_PATH
)

collection = chroma_client.get_or_create_collection(
    name="company_knowledge"
)


# 3. Convert user question into an embedding
def create_query_embedding(question):

    response = ollama_client.embed(
        model=EMBEDDING_MODEL,
        input=f"search_query: {question}"
    )

    return response["embeddings"][0]


# 4. Retrieve relevant documents
def retrieve_documents(question, number_of_results=2):

    query_embedding = create_query_embedding(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(number_of_results, collection.count())
    )

    documents = results["documents"][0]

    return documents


# 5. Generate answer using Qwen
def generate_answer(question, context):

    context_text = "\n\n".join(context)

    prompt = f"""
You are a helpful company assistant.

Answer the user's question using ONLY the provided context.

If the answer is not available in the context,
say that you do not have that information.

Context:
{context_text}

Question:
{question}

Answer:
"""

    response = ollama_client.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# 6. Complete RAG function
def ask_question(question):

    context = retrieve_documents(question)

    if not context:
        return "No relevant information found."

    answer = generate_answer(question, context)

    return answer


# 7. Run chatbot in terminal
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
