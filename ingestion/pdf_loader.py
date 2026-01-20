from pypdf import PdfReader
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class PDFPage:
    file_name: str
    page_number: int
    content: str

class PDFLoader:
    """Handles loading and text extraction from PDF files."""
    
    @staticmethod
    def load_pdf(file, file_name: str) -> List[PDFPage]:
        """
        Reads a PDF file object and extracts text from each page.
        
        Args:
            file: The file object (e.g. from streamlit.file_uploader)
            file_name: The name of the file
            
        Returns:
            List[PDFPage]: A list of PDFPage objects containing text and metadata.
        """
        pages = []
        try:
            reader = PdfReader(file)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    pages.append(PDFPage(
                        file_name=file_name,
                        page_number=i + 1,
                        content=text
                    ))
        except Exception as e:
            print(f"Error reading {file_name}: {e}")
            return []
            
        return pages
