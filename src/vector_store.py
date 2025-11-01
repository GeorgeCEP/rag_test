"""
FAISS vector store for efficient similarity search
"""

import os
import pickle
from typing import List, Tuple
import faiss
import numpy as np


class FAISSVectorStore:
    """Manages vector embeddings and similarity search using FAISS"""
    
    def __init__(self, dimension: int = 1536, index_type: str = "flat"):
        """
        Initialize the vector store
        
        Args:
            dimension: Dimension of embedding vectors
            index_type: Type of FAISS index (flat, ivf, etc.)
        """
        self.dimension = dimension
        self.index_type = index_type
        
        # Initialize FAISS index
        if index_type == "flat":
            # Flat L2 index for exact search
            self.index = faiss.IndexFlatL2(dimension)
        else:
            # Default to flat index
            self.index = faiss.IndexFlatL2(dimension)
        
        # Store original text chunks for retrieval
        self.texts: List[str] = []
        
        # Track if index is empty
        self.is_trained = False
    
    def add_embeddings(self, embeddings: List[List[float]], texts: List[str]):
        """
        Add embeddings to the vector store
        
        Args:
            embeddings: List of embedding vectors
            texts: List of corresponding text chunks
        """
        if len(embeddings) != len(texts):
            raise ValueError("Number of embeddings must match number of texts")
        
        # Convert to numpy array
        embeddings_array = np.array(embeddings, dtype='float32')
        
        # Add to FAISS index
        self.index.add(embeddings_array)
        
        # Store texts
        self.texts.extend(texts)
        
        # Mark as trained
        self.is_trained = True
        
        print(f"Added {len(embeddings)} vectors to index")
    
    def search(self, query_embedding: List[float], k: int = 5) -> List[Tuple[str, float]]:
        """
        Search for similar vectors
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            List of tuples (text, distance)
        """
        if not self.is_trained:
            return []
        
        # Convert to numpy array
        query = np.array([query_embedding], dtype='float32')
        
        # Search
        distances, indices = self.index.search(query, k)
        
        # Return results with texts
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if idx < len(self.texts):
                results.append((self.texts[idx], float(dist)))
        
        return results
    
    def save(self, filepath: str):
        """
        Save the index and texts to disk
        
        Args:
            filepath: Path to save the index
        """
        index_dir = os.path.dirname(filepath)
        if index_dir and not os.path.exists(index_dir):
            os.makedirs(index_dir)
        
        # Save FAISS index
        faiss.write_index(self.index, filepath)
        
        # Save texts
        texts_filepath = filepath.replace('.index', '_texts.pkl')
        with open(texts_filepath, 'wb') as f:
            pickle.dump(self.texts, f)
        
        print(f"Saved index to {filepath}")
    
    def load(self, filepath: str):
        """
        Load the index and texts from disk
        
        Args:
            filepath: Path to load the index from
        """
        if not os.path.exists(filepath):
            print(f"Index file {filepath} not found")
            return
        
        # Load FAISS index
        self.index = faiss.read_index(filepath)
        
        # Load texts
        texts_filepath = filepath.replace('.index', '_texts.pkl')
        if os.path.exists(texts_filepath):
            with open(texts_filepath, 'rb') as f:
                self.texts = pickle.load(f)
        else:
            self.texts = []
        
        # Get dimension from loaded index
        self.dimension = self.index.d
        self.is_trained = True
        
        print(f"Loaded index from {filepath}")
        print(f"Index contains {self.index.ntotal} vectors")
    
    def get_size(self) -> int:
        """Get the number of vectors in the index"""
        return self.index.ntotal if self.is_trained else 0
    
    def clear(self):
        """Clear all vectors from the index"""
        if self.index_type == "flat":
            self.index = faiss.IndexFlatL2(self.dimension)
        else:
            self.index = faiss.IndexFlatL2(self.dimension)
        
        self.texts = []
        self.is_trained = False

