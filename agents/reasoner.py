from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from utils.prompts import REASONER_PROMPT
from ingestion.chunker import DocChunk
from typing import List, Tuple

class ReasonerAgent:
    """Agent responsible for synthesizing an answer from the retrieved context."""
    
    def __init__(self, model_name: str = "gemini-3-flash-preview"):
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
        self.prompt = PromptTemplate(
            template=REASONER_PROMPT,
            input_variables=["context", "question"]
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    def reason(self, query: str, chunks: List[DocChunk]) -> str:
        """
        Generates an answer for a specific query using provided chunks.
        
        Args:
            query: The specific sub-query.
            chunks: List of retrieved DocChunks.
            
        Returns:
            str: The synthesized answer.
        """
        # Format context with metadata
        context = "\n\n".join(
            [f"Source: {c.metadata['file_name']} (Page {c.metadata['page_number']})\nContent: {c.content}" 
             for c in chunks]
        )
        
        return self.chain.invoke({"context": context, "question": query})

    def synthesize_final_answer(self, plan_results: List[Tuple[str, str]]) -> str:
        """
        (Optional) Could be used to merge all sub-answers into one final summary 
        before verification, but for this architecture, we might verify piece-by-piece 
        or verify the whole. Let's provide a simple merger.
        """
        combined = "Here are the findings based on the research goal:\n\n"
        for query, answer in plan_results:
            combined += f"### {query}\n{answer}\n\n"
        return combined
