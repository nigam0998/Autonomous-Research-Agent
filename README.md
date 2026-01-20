# Autonomous AI Research Agent (RAG)

## Overview
This project maps out a complete, production-quality prototype of an **Autonomous AI Research Agent** for the HackX hackathon. Unlike simple RAG chatbots, this agent is goal-driven: it interprets a high-level research goal, plans sub-tasks, performs semantic search over uploaded private documents, reasons across multiple sources, and produces a final verified answer with strict citations.

## Key Features
- **Goal-Driven**: Takes a research goal, not just a keyword query.
- **Autonomous Planning**: Breaks goals into sub-questions.
- **Multi-Step Reasoning**: Synthesizes information from multiple PDF chunks.
- **Hallucination Control**: Answers strictly from retrieved context.
- **Transparency**: Provides exact source citations (Document Name + Page Number).

## Architecture
The system follows a modular agentic pipeline:

```
User Goal
  ↓
[ResearchAgent]
  ├── [PlannerAgent] (Decomposes goal into sub-queries)
  ├── [RetrieverAgent] (Semantic search using FAISS & Sentence-Transformers)
  ├── [ReasonerAgent] (Synthesizes & removes redundancy)
  ├── [VerifierAgent] (Ensures grounding & adds citations)
  ↓
Final Answer + Sources
```

## Tech Stack
- **Language**: Python 3.10+
- **Orchestration**: LangChain
- **UI**: Streamlit
- **Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Vector Store**: FAISS (Local)
- **PDF Parsing**: PyPDF
- **LLM**: Google Gemini (`gemini-3-flash-preview`) or Local Ollama

## Setup Instructions

### Prerequisites
- Python 3.10+ installed
- Google Gemini API Key or Ollama installed locally

### Installation

1.  **Clone the repository** (if applicable) or navigate to the project folder.
2.  **Create a virtual environment**:
    ```bash
    python -m venv venv
    .\venv\Scripts\activate  # Windows
    # source venv/bin/activate  # Mac/Linux
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
4.  **Set up Environment Variables**:
    - Create a `.env` file in the `rag-agent` root.
    - Add your Google Gemini API Key:
      ```
      GOOGLE_API_KEY=AIzaSy...
      ```

### Running the Application

```bash
streamlit run app.py
```

## Usage
1.  Open the Streamlit app in your browser.
2.  Upload one or more PDF documents (e.g., research papers, financial reports).
3.  Enter a detailed **Research Goal** (e.g., "Analyze the impact of AI on healthcare costs based on these reports").
4.  Watch the agent plan, retrieve, and reason.
5.  View the final answer with specific citations.

## HackX Alignment
This project demonstrates advanced agentic capabilities:
- **Autonomy**: Loop-based execution without user hand-holding.
- **Reliability**: grounding answers in provided data.
- **Complexity**: Handling multi-document reasoning, not just single-step retrieval.

## Future Improvements
- Add a "Critic" agent to self-correct plans.
- Support more file types (docx, txt).
- Dockerize the application for easier deployment.
