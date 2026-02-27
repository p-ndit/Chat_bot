from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# -----------------------
# Vector DB
# -----------------------
persistent_directory = "db/chroma_db"

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embeddings
)

# -----------------------
# Local chat model
# -----------------------
model = ChatOllama(model="phi3")

# -----------------------
# Conversation memory
# -----------------------
chat_history = []


def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")

    # Step 1: Query rewriting
    if chat_history:
        messages = [
            SystemMessage(
                content="Rewrite the user's question into a standalone search query using chat history."
            )
        ] + chat_history + [
            HumanMessage(content=f"New question: {user_question}")
        ]

        result = model.invoke(messages)
        search_question = result.content.strip()
        print(f"Searching for: {search_question}")

    else:
        search_question = user_question

    # Step 2: Retrieval
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)

    print(f"Found {len(docs)} documents")

    # Step 3: Grounded answer
    combined_input = f"""
Answer the question only using the provided context.

Question: {user_question}

Context:
{"\n".join([doc.page_content for doc in docs])}

If the answer is not present, say:
"I don't have enough information."
"""

    messages = [
        SystemMessage(
            content="You are a factual assistant that answers only from context."
        )
    ] + chat_history + [
        HumanMessage(content=combined_input)
    ]

    result = model.invoke(messages)
    answer = result.content

    # Step 4: Store memory
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    print(f"Answer: {answer}")
    return answer


def start_chat():
    print("Ask me questions! Type 'quit' to exit.")

    while True:
        question = input("\nYour question: ")

        if question.lower() == "quit":
            print("Goodbye!")
            break

        ask_question(question)


if __name__ == "__main__":
    start_chat()