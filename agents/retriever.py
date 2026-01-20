from typing import List, Dict, Tuple
from vectorstore.faiss_store import FaissStore
from embeddings.embedder import Embedder
from ingestion.chunker import DocChunk

class RetrieverAgent:
    """Agent responsible for retrieving relevant documents for each sub-query."""
    
    def __init__(self, vector_store: FaissStore, embedder: Embedder):
        self.vector_store = vector_store
        self.embedder = embedder

    def retrieve(self, queries: List[str], k: int = 3) -> Dict[str, List[DocChunk]]:
        """
        Retrieves documents for a list of queries.
        
        Args:
            queries: List of sub-queries.
            k: Top-k chunks per query.
            
        Returns:
            Dict[str, List[DocChunk]]: Mapping of query to retrieved chunks.
        """
        results = {}
        for query in queries:
            embedding = self.embedder.embed_texts([query])
            search_results = self.vector_store.search(embedding, k=k)
            # Unpack tuples (chunk, score) -> just chunks for simple reasoning
            results[query] = [res[0] for res in search_results]
        return results
