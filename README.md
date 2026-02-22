# RAG Application

A **Retrieval Augmented Generation** app that uses **100% free local models**—no API keys needed.

## Stack

| Component | Model | Cost |
|-----------|-------|------|
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | Free (runs locally) |
| Vector Store | FAISS | Free (local, no sqlite) |
| LLM | Ollama (llama3.2) | Free (local) |

## Setup

### 1. Install Ollama

- Download and install: [ollama.ai](https://ollama.ai)
- Pull the default model:
  ```bash
  ollama pull llama3.2
  ```
- Ensure Ollama is running (it usually starts with the app)

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the App

```bash
streamlit run app.py
```

## Usage

1. Open the app in your browser (typically http://localhost:8501)
2. Upload a PDF in the sidebar
3. Click **Build knowledge base**
4. Ask questions about the content

## Requirements

- Python 3.10+
- ~2GB RAM for embeddings model
- Ollama with llama3.2 (additional RAM as per model)

## Troubleshooting

**Import errors (uuid_utils DLL, is_data_content_block)**

The app pins LangChain 0.2.x to avoid these Windows compatibility issues. Reinstall in a clean environment:

```bash
pip uninstall langchain langchain-core langchain-community langchain-ollama -y
pip install -r requirements.txt
```

