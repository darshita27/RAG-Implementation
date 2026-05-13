from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

# Load environment variables
load_dotenv()

# Connect to vector DB
persistent_directory = "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model
)

# Local LLM (NO OPENAI)
llm = OllamaLLM(model="tinyllama")

# Store conversation
chat_history = []

def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")

    # Step 1: Reformulate question using history (simple version)
    if chat_history:
        history_text = "\n".join([msg.content for msg in chat_history])
        search_question = f"{history_text}\nUser: {user_question}"
    else:
        search_question = user_question

    # Step 2: Retrieve docs
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)

    print(f"Found {len(docs)} relevant documents:")

    context = "\n\n".join([doc.page_content for doc in docs])

    # Step 3: Prompt
    prompt = f"""
You are a helpful assistant.

Answer ONLY from the context below.
If answer is not found, say "Not found".

Context:
{context}

Question:
{user_question}

Answer:
"""

    # Step 4: Generate answer
    answer = llm.invoke(prompt)

    print(f"\nAnswer: {answer}")

    # Step 5: Save history
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    return answer


def start_chat():
    print("Ask me questions! Type 'quit' to exit.")

    while True:
        question = input("\nYour question: ")

        if question.lower() == 'quit':
            print("Goodbye!")
            break

        ask_question(question)


if __name__ == "__main__":
    start_chat()