"""
RAG (Retrieval-Augmented Generation) engine
"""

import os
from typing import List, Dict
import openai
from dotenv import load_dotenv

from src.embeddings import EmbeddingGenerator
from src.vector_store import FAISSVectorStore

load_dotenv()


class RAGEngine:
    """Main RAG engine combining retrieval and generation"""
    
    def __init__(self, 
                 embedding_model: str = "text-embedding-ada-002",
                 chat_model: str = "gpt-3.5-turbo"):
        """
        Initialize the RAG engine
        
        Args:
            embedding_model: Model for generating embeddings
            chat_model: Model for generating responses
        """
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        
        # Initialize components
        self.embedding_generator = EmbeddingGenerator(model=embedding_model)
        self.vector_store = FAISSVectorStore(dimension=self.embedding_generator.get_embedding_dimension())
        
        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.client = openai.OpenAI(api_key=api_key)
    
    def add_documents(self, texts: List[str]):
        """
        Add documents to the vector store
        
        Args:
            texts: List of text chunks to add
        """
        print(f"Generating embeddings for {len(texts)} chunks...")
        
        # Generate embeddings in batches to avoid rate limits
        batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.embedding_generator.generate_embeddings(batch)
            all_embeddings.extend(embeddings)
            
            if (i // batch_size + 1) % 10 == 0:
                print(f"Processed {i + len(batch)} embeddings...")
        
        # Add to vector store
        self.vector_store.add_embeddings(all_embeddings, texts)
        print("Documents added successfully!")
    
    def retrieve_context(self, query: str, k: int = 5) -> List[str]:
        """
        Retrieve relevant context for a query
        
        Args:
            query: User query
            k: Number of chunks to retrieve
            
        Returns:
            List of relevant text chunks
        """
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query)
        
        # Search vector store
        results = self.vector_store.search(query_embedding, k=k)
        
        # Return texts only (not distances)
        return [text for text, _ in results]
    
    def generate_response(self, query: str, context: List[str], k: int = 5) -> Dict[str, any]:
        """
        Generate a response using RAG
        
        Args:
            query: User query
            context: Retrieved context chunks
            k: Number of chunks to retrieve (if context not provided)
            
        Returns:
            Dictionary with response and metadata
        """
        # Retrieve context if not provided
        if not context:
            context = self.retrieve_context(query, k=k)
        
        # Create prompt with context
        context_text = "\n\n".join(context)
        
        system_prompt = """You are a helpful AI assistant that answers questions based on the provided context. 
        If the answer cannot be found in the context, say so. Be concise and accurate."""
        
        user_prompt = f"""Context:
{context_text}

Question: {query}

Answer:"""
        
        try:
            # Generate response using OpenAI
            response = self.client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            
            answer = response.choices[0].message.content
            
            return {
                "answer": answer,
                "sources": context,
                "num_sources": len(context)
            }
            
        except Exception as e:
            return {
                "answer": f"Error generating response: {e}",
                "sources": context,
                "num_sources": len(context)
            }
    
    def query(self, question: str, k: int = 5) -> Dict[str, any]:
        """
        Full RAG query pipeline
        
        Args:
            question: User question
            k: Number of chunks to retrieve
            
        Returns:
            Dictionary with answer and metadata
        """
        return self.generate_response(question, context=None, k=k)
    
    def save_index(self, filepath: str):
        """Save the vector store index"""
        self.vector_store.save(filepath)
    
    def load_index(self, filepath: str):
        """Load the vector store index"""
        self.vector_store.load(filepath)
    
    def get_index_size(self) -> int:
        """Get the number of documents in the index"""
        return self.vector_store.get_size()

