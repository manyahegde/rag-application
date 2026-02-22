"""RAG pipeline using free local models: sentence-transformers + Ollama."""

import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Embedding model (runs locally, free)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Ollama model (run: ollama pull llama3.2)
LLM_MODEL = "llama3.2"


def get_embeddings():
    """Create HuggingFace embeddings (local, free)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def load_pdf(file_path: str):
    """Load and split PDF documents."""
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return text_splitter.split_documents(documents)


def create_vector_store(documents, persist_directory: str = "./faiss_index"):
    """Create FAISS vector store from documents (no sqlite required)."""
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings,
    )
    vector_store.save_local(persist_directory)
    return vector_store


def load_vector_store(persist_directory: str = "./faiss_index"):
    """Load existing FAISS vector store."""
    embeddings = get_embeddings()
    return FAISS.load_local(
        persist_directory,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_rag_chain(vector_store, model_name: str = LLM_MODEL):
    """Build the RAG chain with Ollama LLM."""
    llm = ChatOllama(model=model_name, temperature=0.2)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    system_prompt = """Answer the question based only on the following context.
If the context doesn't contain relevant information, say so.
Keep answers concise and accurate.

Context:
{context}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    document_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, document_chain)


def process_file(uploaded_file) -> str:
    """Save uploaded file to temp location and return path."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        return tmp.name
