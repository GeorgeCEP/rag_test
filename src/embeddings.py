"""
OpenAI embeddings module for vector generation
"""

import os
from typing import List
import openai
from dotenv import load_dotenv

load_dotenv()


class EmbeddingGenerator:
    """Generates embeddings using OpenAI's embedding model"""
    
    def __init__(self, model: str = "text-embedding-ada-002"):
        """
        Initialize the embedding generator
        
        Args:
            model: OpenAI embedding model to use
        """
        self.model = model
        api_key = os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found in environment variables. "
                "Please set it in your .env file."
            )
        
        openai.api_key = api_key
        self.client = openai.OpenAI(api_key=api_key)
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        try:
            response = self.client.embeddings.create(
                input=texts,
                model=self.model
            )
            
            embeddings = [item.embedding for item in response.data]
            return embeddings
            
        except Exception as e:
            print(f"Error generating embeddings: {e}")
            return []
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate a single embedding for a text
        
        Args:
            text: Text string to embed
            
        Returns:
            Embedding vector
        """
        try:
            response = self.client.embeddings.create(
                input=[text],
                model=self.model
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return []
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings for this model"""
        # text-embedding-ada-002 has 1536 dimensions
        return 1536

