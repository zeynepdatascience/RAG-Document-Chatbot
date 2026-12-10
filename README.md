# RAG Document Chatbot

Ask questions about a PDF and get answers based on the document's own text, not only on what the language model already knows.

This was a team project built with a classmate during the TechPro Education Data Science program. The repository holds two versions of the same idea.

## How it works

1. Load the PDF and split it into overlapping chunks (1000 characters).
2. Turn each chunk into an embedding vector with a HuggingFace model.
3. Store the vectors in a vector database (FAISS or Chroma).
4. For a question, find the most similar chunks and pass them to the LLM as context.
5. The LLM answers using that context.

## Versions

| Folder | Vector store | Embeddings | LLM | Interface |
|---|---|---|---|---|
| `RAG_Faiss_HaggingFace` | FAISS | HuggingFace (default sentence-transformers) | Mixtral-8x7B-Instruct (HuggingFace Endpoint) | Streamlit app, upload any PDF |
| `RAG_Chroma_HaggingFace_OpenAI` | Chroma | BAAI/bge-base-en | GPT-3.5 (OpenAI) | Jupyter notebook |

## Checking the answers

Retrieval was tested on its own before adding the LLM: for a sample question the retrieved chunks were printed and read, to see whether the right part of the document came back. The final answers were then compared with the source text.

## Run the Streamlit app

```bash
cd RAG_Faiss_HaggingFace
python -m venv my_env && source my_env/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your own HuggingFace token
streamlit run app2.py
```

The Chroma notebook needs `OPENAI_API_KEY` in a `.env` file in its folder.

API keys are never committed; `.env` is in `.gitignore`.

## Tech

Python, LangChain, FAISS, Chroma, HuggingFace, OpenAI API, Streamlit
