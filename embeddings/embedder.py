from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

class Embedder:
    """Wrapper for Sentence-Transformers to generate embeddings."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        # Load model on CPU (or GPU if available, though usually CPU is fine for this scale)
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generates embeddings for a list of texts.
        
        Args:
            texts: List of strings to embed.
            
        Returns:
            np.ndarray: Array of embeddings.
        """
        if not texts:
            return np.array([])
        return self.model.encode(texts, convert_to_numpy=True)
