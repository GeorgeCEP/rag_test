"""
Data loading and processing module for document ingestion
"""

import os
from typing import List
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter


class DataLoader:
    """Handles loading and processing of documents"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the data loader
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    
    def load_pdf(self, file_path: str) -> List[str]:
        """
        Load and extract text from a PDF file
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of text chunks
        """
        try:
            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            
            # Split into chunks
            chunks = self.text_splitter.split_text(text)
            return chunks
        except Exception as e:
            print(f"Error loading PDF {file_path}: {e}")
            return []
    
    def load_txt(self, file_path: str) -> List[str]:
        """
        Load and process a text file
        
        Args:
            file_path: Path to the text file
            
        Returns:
            List of text chunks
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            # Split into chunks
            chunks = self.text_splitter.split_text(text)
            return chunks
        except Exception as e:
            print(f"Error loading text file {file_path}: {e}")
            return []
    
    def load_directory(self, directory: str) -> List[str]:
        """
        Load all supported documents from a directory
        
        Args:
            directory: Path to directory containing documents
            
        Returns:
            List of all text chunks from all documents
        """
        all_chunks = []
        
        if not os.path.exists(directory):
            print(f"Directory {directory} does not exist")
            return all_chunks
        
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            
            if filename.endswith('.pdf'):
                chunks = self.load_pdf(file_path)
                all_chunks.extend(chunks)
                print(f"Loaded {len(chunks)} chunks from {filename}")
            elif filename.endswith('.txt'):
                chunks = self.load_txt(file_path)
                all_chunks.extend(chunks)
                print(f"Loaded {len(chunks)} chunks from {filename}")
        
        return all_chunks
    
    def get_chunk_count(self, chunks: List[str]) -> int:
        """Get the total number of chunks"""
        return len(chunks)
    
    def get_total_characters(self, chunks: List[str]) -> int:
        """Get total character count across all chunks"""
        return sum(len(chunk) for chunk in chunks)

