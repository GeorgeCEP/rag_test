"""
Streamlit application for RAG Chatbot
"""

import streamlit as st
import os
from pathlib import Path

from src.data_loader import DataLoader
from src.rag_engine import RAGEngine

# Page configuration
st.set_page_config(
    page_title="RAG Chatbot Prototype",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if 'rag_engine' not in st.session_state:
    st.session_state.rag_engine = None
if 'index_built' not in st.session_state:
    st.session_state.index_built = False
if 'messages' not in st.session_state:
    st.session_state.messages = []


def main():
    # Title and description
    st.title("🤖 RAG Chatbot Prototype")
    st.markdown("""
    A **Retrieval-Augmented Generation** system demonstrating AI capabilities with:
    - OpenAI GPT models for generation
    - Vector embeddings for semantic search
    - FAISS for efficient similarity search
    """)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        chat_model = st.selectbox(
            "Chat Model",
            ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo-preview"],
            help="Select the GPT model for generating responses"
        )
        
        st.divider()
        
        # Data loading section
        st.header("📚 Load Documents")
        
        # Check for existing documents
        data_dir = Path("data")
        existing_files = []
        if data_dir.exists():
            existing_files = list(data_dir.glob("*.pdf")) + list(data_dir.glob("*.txt"))
        
        if existing_files:
            st.success(f"Found {len(existing_files)} documents in data/")
            if st.button("📖 Load Existing Documents", type="primary"):
                load_documents(data_dir, chat_model)
        else:
            st.info("No documents found. Add PDF or TXT files to the data/ directory.")
        
        # Upload new documents
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=['pdf', 'txt'],
            accept_multiple_files=True
        )
        
        if uploaded_files and st.button("📤 Process Uploaded Files", type="primary"):
            process_uploaded_files(uploaded_files, chat_model)
        
        st.divider()
        
        # Index management
        st.header("💾 Index Management")
        
        index_dir = Path("indexes")
        index_dir.mkdir(exist_ok=True)
        
        # Save index
        if st.session_state.index_built:
            if st.button("💾 Save Index"):
                save_index()
        
        # Load existing index
        existing_indexes = list(index_dir.glob("*.index"))
        if existing_indexes:
            st.success(f"Found {len(existing_indexes)} saved index(es)")
            selected_index = st.selectbox(
                "Load Index",
                [idx.name for idx in existing_indexes],
                help="Load a previously saved index"
            )
            
            if st.button("📂 Load Selected Index"):
                load_index(selected_index, chat_model)
    
    # Main chat interface
    st.header("💬 Chat Interface")
    
    if not st.session_state.index_built:
        st.warning("⚠️ Please load documents first to build the index.")
        st.info("""
        **Getting Started:**
        1. Add documents to the `data/` folder OR upload files in the sidebar
        2. Click 'Load Documents' to process and build the vector index
        3. Start asking questions!
        """)
    else:
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "sources" in message and message.get("show_sources"):
                    with st.expander("📄 View Sources"):
                        for i, source in enumerate(message["sources"], 1):
                            st.text(f"Source {i}:")
                            st.text(source[:500] + "..." if len(source) > 500 else source)
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = st.session_state.rag_engine.query(prompt, k=3)
                    
                    answer = response["answer"]
                    sources = response["sources"]
                    
                    st.markdown(answer)
                    
                    # Show sources
                    with st.expander(f"📄 View {len(sources)} Sources"):
                        for i, source in enumerate(sources, 1):
                            st.text(f"Source {i}:")
                            st.text(source[:500] + "..." if len(source) > 500 else source)
                
                # Add to messages
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "show_sources": True
                })
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()


def load_documents(data_dir: Path, chat_model: str):
    """Load documents from directory"""
    try:
        with st.spinner("Loading documents..."):
            # Initialize components
            data_loader = DataLoader(chunk_size=1000, chunk_overlap=200)
            
            if st.session_state.rag_engine is None:
                st.session_state.rag_engine = RAGEngine(chat_model=chat_model)
            
            # Load documents
            chunks = data_loader.load_directory(str(data_dir))
            
            if not chunks:
                st.error("No valid documents found to process.")
                return
            
            st.success(f"Loaded {len(chunks)} chunks from documents")
            
            # Add to RAG engine
            st.info("Building vector index... This may take a few minutes.")
            st.session_state.rag_engine.add_documents(chunks)
            
            st.session_state.index_built = True
            st.success(f"✅ Index built successfully! {st.session_state.rag_engine.get_index_size()} vectors stored.")
            st.rerun()
            
    except Exception as e:
        st.error(f"Error loading documents: {e}")
        if "OPENAI_API_KEY" in str(e):
            st.error("Please set your OPENAI_API_KEY in the .env file")


def process_uploaded_files(uploaded_files: list, chat_model: str):
    """Process uploaded files"""
    try:
        with st.spinner("Processing uploaded files..."):
            # Save uploaded files temporarily
            data_dir = Path("data")
            data_dir.mkdir(exist_ok=True)
            
            all_chunks = []
            data_loader = DataLoader(chunk_size=1000, chunk_overlap=200)
            
            for uploaded_file in uploaded_files:
                # Save file
                file_path = data_dir / uploaded_file.name
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.read())
                
                # Load and process
                if uploaded_file.name.endswith('.pdf'):
                    chunks = data_loader.load_pdf(str(file_path))
                elif uploaded_file.name.endswith('.txt'):
                    chunks = data_loader.load_txt(str(file_path))
                else:
                    chunks = []
                
                all_chunks.extend(chunks)
            
            if not all_chunks:
                st.error("No valid content extracted from files.")
                return
            
            st.success(f"Processed {len(uploaded_files)} files into {len(all_chunks)} chunks")
            
            # Add to RAG engine
            if st.session_state.rag_engine is None:
                st.session_state.rag_engine = RAGEngine(chat_model=chat_model)
            
            st.info("Building vector index... This may take a few minutes.")
            st.session_state.rag_engine.add_documents(all_chunks)
            
            st.session_state.index_built = True
            st.success(f"✅ Index built successfully! {st.session_state.rag_engine.get_index_size()} vectors stored.")
            st.rerun()
            
    except Exception as e:
        st.error(f"Error processing files: {e}")
        if "OPENAI_API_KEY" in str(e):
            st.error("Please set your OPENAI_API_KEY in the .env file")


def save_index():
    """Save the current index"""
    try:
        index_path = "indexes/rag_index.index"
        st.session_state.rag_engine.save_index(index_path)
        st.success(f"✅ Index saved to {index_path}")
    except Exception as e:
        st.error(f"Error saving index: {e}")


def load_index(selected_index: str, chat_model: str):
    """Load a saved index"""
    try:
        with st.spinner("Loading index..."):
            if st.session_state.rag_engine is None:
                st.session_state.rag_engine = RAGEngine(chat_model=chat_model)
            
            index_path = f"indexes/{selected_index}"
            st.session_state.rag_engine.load_index(index_path)
            
            st.session_state.index_built = True
            st.success(f"✅ Index loaded successfully! {st.session_state.rag_engine.get_index_size()} vectors available.")
            st.rerun()
            
    except Exception as e:
        st.error(f"Error loading index: {e}")


if __name__ == "__main__":
    main()

