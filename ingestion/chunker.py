from langchain_text_splitters import RecursiveCharacterTextSplitter
from ingestion.pdf_loader import PDFPage
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class DocChunk:
    content: str
    metadata: Dict

class Chunker:
    """Splits PDF pages into smaller chunks for embedding."""
    
    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 100):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def chunk_documents(self, pages: List[PDFPage]) -> List[DocChunk]:
        """
        Splits a list of PDFPages into valid chunks.
        
        Args:
            pages: List of PDFPage objects from the loader.
            
        Returns:
            List[DocChunk]: List of chunks with content and metadata.
        """
        chunks = []
        for page in pages:
            split_texts = self.splitter.split_text(page.content)
            for text in split_texts:
                chunks.append(DocChunk(
                    content=text,
                    metadata={
                        "file_name": page.file_name,
                        "page_number": page.page_number
                    }
                ))
        return chunks
