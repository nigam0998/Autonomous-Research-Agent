
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ingestion.chunker import Chunker, DocChunk
from ingestion.pdf_loader import PDFPage
from embeddings.embedder import Embedder
from vectorstore.faiss_store import FaissStore
import numpy as np

def test_chunker():
    print("Testing Chunker...")
    chunker = Chunker(chunk_size=100, chunk_overlap=20)
    page = PDFPage(file_name="test.pdf", page_number=1, content="This is a test sentence. " * 10)
    chunks = chunker.chunk_documents([page])
    assert len(chunks) > 0
    assert isinstance(chunks[0], DocChunk)
    print("✅ Chunker Passed")

def test_embedder():
    print("Testing Embedder (this may take a moment to load model)...")
    embedder = Embedder() # uses default model
    text = "Hello world"
    embedding = embedder.embed_texts([text])
    assert embedding.shape == (1, 384)
    print("✅ Embedder Passed")

def test_faiss_store():
    print("Testing FAISS Store...")
    store = FaissStore()
    
    # Create dummy data
    chunks = [
        DocChunk(content="Apple is a fruit.", metadata={"id": 1}),
        DocChunk(content="Sky is blue.", metadata={"id": 2})
    ]
    
    # Mock embeddings
    # We need 384 dim
    emb1 = np.random.rand(1, 384).astype('float32')
    emb2 = np.random.rand(1, 384).astype('float32')
    
    input_embs = np.vstack([emb1, emb2])
    
    store.add_documents(chunks, input_embs)
    
    # Search
    results = store.search(emb1, k=1)
    assert len(results) == 1
    assert results[0][0].content == "Apple is a fruit."
    print("✅ FAISS Store Passed")

if __name__ == "__main__":
    try:
        test_chunker()
        test_faiss_store()
        test_embedder() # Run last as it's heaviest
        print("\n🎉 All Component Tests Passed!")
    except Exception as e:
        print(f"\n❌ Test Failed: {e}")
        import traceback
        traceback.print_exc()
