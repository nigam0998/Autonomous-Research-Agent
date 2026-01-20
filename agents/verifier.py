from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from utils.prompts import VERIFIER_PROMPT
from ingestion.chunker import DocChunk
from typing import List

class VerifierAgent:
    """Agent responsible for verifying the answer and adding citations."""
    
    def __init__(self, model_name: str = "gemini-3-flash-preview"):
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
        self.prompt = PromptTemplate(
            template=VERIFIER_PROMPT,
            input_variables=["draft", "chunks"]
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    def verify(self, draft_answer: str, chunks: List[DocChunk]) -> str:
        """
        Verifies the draft answer against the chunks and adds citations.
        
        Args:
            draft_answer: The synthesized answer from Reasoner.
            chunks: The source chunks used for that answer.
            
        Returns:
            str: Verified answer with citations.
        """
        # Context just needs to show content to verify claims
        chunk_text = "\n\n".join(
            [f"[ID: {c.metadata['file_name']}, Page: {c.metadata['page_number']}] {c.content}" 
             for c in chunks]
        )
        
        return self.chain.invoke({"draft": draft_answer, "chunks": chunk_text})
