import os
from dotenv import load_dotenv

# Document loading
from langchain_community.document_loaders import TextLoader, DirectoryLoader

# Chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Local embeddings (FREE)
from langchain_community.embeddings import HuggingFaceEmbeddings

# Vector DB
from langchain_chroma import Chroma


load_dotenv()


# ---------------------------
# 1. Load documents
# ---------------------------
def load_documents(docs_path="docs"):
    """Load all text files from the docs directory"""
    print(f"Loading documents from {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(
            f"The directory {docs_path} does not exist. Create it and add your files."
        )

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}.")

    print(f"Loaded {len(documents)} documents.")
    return documents


# ---------------------------
# 2. Chunking
# ---------------------------
def split_documents(documents, chunk_size=800, chunk_overlap=100):
    """Split documents into chunks"""
    print("Splitting documents into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")
    return chunks


# ---------------------------
# 3. Create vector store
# ---------------------------
def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """Create and persist ChromaDB vector store"""
    print("Creating embeddings and storing in ChromaDB...")

    # FREE local embeddings
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    print(f"Vector store saved at: {persist_directory}")
    return vectorstore


# ---------------------------
# 4. Main pipeline
# ---------------------------
def main():
    print("Starting RAG ingestion pipeline...")

    documents = load_documents("docs")
    chunks = split_documents(documents)
    vectorstore = create_vector_store(chunks)

    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()