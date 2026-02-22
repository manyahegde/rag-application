"""RAG Application - Streamlit UI with free local models."""

import os
import streamlit as st
from rag import (
    load_pdf,
    create_vector_store,
    load_vector_store,
    get_rag_chain,
    process_file,
)

PERSIST_DIR = "./faiss_index"


def init_session_state():
    """Initialize session state."""
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None
    if "documents_loaded" not in st.session_state:
        st.session_state.documents_loaded = False


def main():
    st.set_page_config(
        page_title="RAG Application",
        page_icon="📚",
        layout="centered",
    )
    st.title("📚 RAG Application")
    st.caption("Retrieval Augmented Generation using free local models (Ollama + sentence-transformers)")

    init_session_state()

    # Sidebar: Document upload
    with st.sidebar:
        st.header("Documents")
        st.markdown("""
        **Setup (one-time):**
        1. Install [Ollama](https://ollama.ai)
        2. Run: `ollama pull llama3.2`
        3. Upload a PDF below
        """)

        uploaded_file = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            help="Upload a PDF to build the knowledge base",
        )

        if uploaded_file:
            if st.button("Build knowledge base"):
                with st.spinner("Processing PDF..."):
                    try:
                        file_path = process_file(uploaded_file)
                        documents = load_pdf(file_path)
                        os.unlink(file_path)

                        if not documents:
                            st.error("No text extracted from PDF.")
                        else:
                            st.session_state.vector_store = create_vector_store(
                                documents,
                                persist_directory=PERSIST_DIR,
                            )
                            st.session_state.documents_loaded = True
                            st.success(f"Indexed {len(documents)} chunks.")
                    except Exception as e:
                        st.error(f"Error: {e}")

        # Try to load existing vector store
        if not st.session_state.documents_loaded and os.path.exists(PERSIST_DIR):
            if st.button("Load existing knowledge base"):
                try:
                    st.session_state.vector_store = load_vector_store(PERSIST_DIR)
                    st.session_state.documents_loaded = True
                    st.success("Loaded existing knowledge base.")
                except Exception as e:
                    st.error(f"Error: {e}")

    # Main chat area
    if st.session_state.documents_loaded:
        if st.session_state.rag_chain is None:
            with st.spinner("Initializing RAG chain..."):
                st.session_state.rag_chain = get_rag_chain(st.session_state.vector_store)

        question = st.chat_input("Ask a question about your documents...")

        if question:
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = st.session_state.rag_chain.invoke({"input": question})
                        answer = response["answer"]
                        st.markdown(answer)

                        with st.expander("Sources"):
                            for i, doc in enumerate(response.get("context", []), 1):
                                st.markdown(f"**Chunk {i}:**")
                                st.text(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
                                st.divider()
                    except Exception as e:
                        st.error(f"Error: {e}. Make sure Ollama is running (`ollama serve`) and you have pulled the model (`ollama pull llama3.2`).")
    else:
        st.info("👈 Upload a PDF in the sidebar to get started.")
        st.markdown("""
        **This RAG app uses:**
        - **Embeddings:** sentence-transformers/all-MiniLM-L6-v2 (runs locally)
        - **Vector store:** FAISS (local)
        - **LLM:** Ollama with llama3.2 (local, free)
        """)


if __name__ == "__main__":
    main()
