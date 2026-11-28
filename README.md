# RAG Document Q&A

A Retrieval-Augmented Generation app: upload PDF/TXT files and ask questions answered from their content, with source citations.

## Architecture
Documents -> Text extraction (pypdf) -> Chunking (800 chars, 150 overlap) -> Embeddings (all-MiniLM-L6-v2) -> FAISS vector index -> Top-k retrieval -> LLM (Llama 3.3 via Groq) -> Answer + sources

## Tech stack
Python, Streamlit, FAISS, Sentence-Transformers, Groq API

## Setup
```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key      # free key from console.groq.com (Windows: set GROQ_API_KEY=your_key)
streamlit run app.py
```
Without an API key the app still works and shows the retrieved passages.

## Usage
1. Upload files in the sidebar and click **Index documents**
2. Ask questions in the chat box
3. Open **Sources** to see which chunks were used

## Future improvements
Hybrid search, reranking, conversation memory, evaluation metrics.

## Author
Name: Harsh Pandey
Course: B.Tech CS (DS+AI)


