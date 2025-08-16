# fraud-rag/models/rag/query.py
from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

# Paths
BASE_DIR = Path(__file__).resolve().parents[2]
INDEX_DIR = BASE_DIR / "indexes"
INDEX_PATH = INDEX_DIR / "playbooks.index"

# Load embeddings & FAISS vector store
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(str(INDEX_PATH), embeddings, allow_dangerous_deserialization=True)

# Define prompt template
PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a fraud investigation assistant. Answer based on provided context."),
    ("human", "Question: {q}\n\nContext:\n{context}")
])

# Load LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def query_rag(question: str):
    # Retrieve top 3 relevant chunks
    docs = vectorstore.as_retriever(search_kwargs={"k": 3}).get_relevant_documents(question)
    context = "\n\n---\n\n".join([d.page_content for d in docs])
    msg = PROMPT.format(q=question, context=context)
    out = llm.invoke(msg)
    return out.content

if __name__ == "__main__":
    while True:
        q = input("\n❓ Ask a question (or type 'exit'): ")
        if q.lower() == "exit":
            break
        answer = query_rag(q)
        print("💡 Answer:", answer)
