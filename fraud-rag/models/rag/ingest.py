# fraud-rag/models/rag/ingest.py
import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Paths
BASE_DIR = Path(__file__).resolve().parents[2]
PLAYBOOKS_DIR = BASE_DIR / "data" / "playbooks"
VECTOR_DB_DIR = BASE_DIR / "vectorstore"
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

# Load documents
def load_documents(data_dir):
    docs = []
    for file in os.listdir(data_dir):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(data_dir, file))
            docs.extend(loader.load())
        elif file.endswith(".txt"):
            loader = TextLoader(os.path.join(data_dir, file), encoding="utf-8")
            docs.extend(loader.load())
    return docs

# Split into chunks
def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(docs)

# Create embeddings
def create_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Store embeddings locally
def store_embeddings(docs, embeddings, persist_dir):
    db = FAISS.from_documents(docs, embeddings)
    db.save_local(persist_dir)
    print(f"✅ Vector store saved at {persist_dir}")

if __name__ == "__main__":
    print("🚀 Starting ingestion process...")
    documents = load_documents(PLAYBOOKS_DIR)
    print(f"✅ Loaded {len(documents)} documents.")
    chunks = split_documents(documents)
    print(f"✅ Split into {len(chunks)} chunks.")
    embeddings = create_embeddings()
    store_embeddings(chunks, embeddings, VECTOR_DB_DIR)
    print("🎯 Ingestion complete!")
