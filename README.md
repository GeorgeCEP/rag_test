# RAG Chatbot Prototype

A production-ready Retrieval-Augmented Generation (RAG) chatbot that demonstrates advanced AI and vector search capabilities. This project integrates OpenAI's GPT models with FAISS vector embeddings to create an intelligent question-answering system.

## Features

- **Retrieval-Augmented Generation**: Combines semantic search with LLM generation
- **Vector Embeddings**: Uses OpenAI's text-embedding-ada-002 for semantic understanding
- **FAISS Index**: Efficient similarity search for document retrieval
- **Streamlit UI**: Modern, interactive chatbot interface
- **Document Processing**: Support for PDF and text files
- **Chunking Strategy**: Intelligent text splitting for optimal retrieval

## Architecture

1. **Data Ingestion**: Documents are loaded and processed
2. **Embedding Generation**: Text is converted to vector embeddings
3. **Vector Storage**: FAISS index stores embeddings for fast similarity search
4. **Retrieval**: Semantic search finds relevant document chunks
5. **Generation**: OpenAI GPT synthesizes answers from retrieved context

## Setup


Quick setup:
1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up environment variables:
```bash
copy .env.example .env  # Windows
# or
cp .env.example .env    # Mac/Linux
# Add your OpenAI API key to .env
```

3. Run the application:
```bash
streamlit run app.py
```

4. Click "Load Existing Documents" in the sidebar to build the index

## Usage

1. Upload documents or use existing data
2. Build the vector index (one-time setup)
3. Ask questions in natural language
4. Receive contextually relevant answers with source citations

## Tech Stack

- **OpenAI API**: GPT-4 and text embeddings
- **FAISS**: Vector similarity search
- **LangChain**: Document processing and orchestration
- **Streamlit**: Web interface
- **Python**: Backend logic

## Project Structure

```
rag_test/
├── app.py                 # Main Streamlit application
├── src/
│   ├── __init__.py
│   ├── data_loader.py    # Document processing
│   ├── embeddings.py     # Embedding generation
│   ├── vector_store.py   # FAISS integration
│   └── rag_engine.py     # RAG query pipeline
├── data/                  # Input documents
├── indexes/               # FAISS index storage
├── .env.example          # Environment template
├── requirements.txt      # Dependencies
└── README.md            # This file
```

## Key Demonstrations

- Vector database integration (FAISS)
- Semantic search capabilities
- RAG implementation patterns
- OpenAI API proficiency
- End-to-end ML pipeline
- Production-ready code structure


