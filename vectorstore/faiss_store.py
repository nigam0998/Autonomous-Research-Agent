import faiss
import numpy as np
from typing import List, Dict, Tuple
from ingestion.chunker import DocChunk

class FaissStore:
    """Manages the FAISS vector index and document retrieval."""
    
    def __init__(self, dimension: int = 384):
        # 384 is the dimension for all-MiniLM-L6-v2
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.chunks: List[DocChunk] = [] # Store chunks in memory to retrieve text later

    def add_documents(self, chunks: List[DocChunk], embeddings: np.ndarray):
        """
        Adds document chunks and their embeddings to the store.
        
        Args:
            chunks: List of DocChunk objects.
            embeddings: Numpy array of embeddings corresponding to chunks.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match.")
        
        if len(chunks) == 0:
            return

        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, k: int = 3) -> List[Tuple[DocChunk, float]]:
        """
        Searches for the top-k most similar chunks.
        
        Args:
            query_embedding: Embedding of the query (1, dimension).
            k: Number of results to return.
            
        Returns:
            List[Tuple[DocChunk, float]]: List of (chunk, distance).
        """
        if self.index.ntotal == 0:
            return []

        # FAISS expects 2D array
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)

        distances, indices = self.index.search(query_embedding, k)
        
        results = []
        for i in range(k):
            idx = indices[0][i]
            if idx != -1 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(distances[0][i])))
        
        return results

    def clear(self):
        """Resets the index."""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.chunks = []
