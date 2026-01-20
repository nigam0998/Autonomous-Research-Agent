from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from utils.prompts import PLANNER_PROMPT
import ast
from typing import List

class PlannerAgent:
    """Agent responsible for decomposing the high-level goal into sub-questions."""
    
    def __init__(self, model_name: str = "gemini-3-flash-preview"):
        self.llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
        self.prompt = PromptTemplate(
            template=PLANNER_PROMPT,
            input_variables=["user_goal"]
        )
        self.chain = self.prompt | self.llm | StrOutputParser()

    def plan(self, user_goal: str) -> List[str]:
        """
        Generates a list of sub-queries based on the user goal.
        
        Args:
            user_goal: The high-level research goal.
            
        Returns:
            List[str]: A list of sub-queries.
        """
        response = self.chain.invoke({"user_goal": user_goal})
        try:
            # Plan should be a python list string
            # We use ast.literal_eval for safe evaluation
            # Find the list part if there's extra text
            start = response.find('[')
            end = response.rfind(']') + 1
            if start != -1 and end != -1:
                return ast.literal_eval(response[start:end])
            return [user_goal] # Fallback
        except Exception as e:
            print(f"Error parsing plan: {e}")
            return [user_goal]
