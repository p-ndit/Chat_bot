from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.messages import HumanMessage, SystemMessage

# Persistent vector DB
persistent_directory = "db/chroma_db"

# Local embedding model (IMPORTANT: same model used during indexing)
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load Chroma DB
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

# User query
query = "How much did Microsoft pay to acquire GitHub?"

# Retriever
retriever = db.as_retriever(search_kwargs={"k": 5})

# Fetch relevant documents
relevant_docs = retriever.invoke(query)

print(f"User Query: {query}")
print("\n--- Retrieved Context ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")

# Combine query + retrieved documents
combined_input = f"""
Based only on the context below, answer the question.

Question: {query}

Context:
{chr(10).join([doc.page_content for doc in relevant_docs])}

If the answer is not in the context, say:
"I don't have enough information."
"""

# Local LLM using Ollama
LLM_MODEL = "phi3"

model = OllamaLLM(model=LLM_MODEL)

messages = [
    SystemMessage(content="You are a precise and factual assistant."),
    HumanMessage(content=combined_input)
]

# Generate response
result = model.invoke(messages)

print("\n--- Generated Response ---")
print(result)