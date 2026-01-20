import streamlit as st
import os
import shutil
from dotenv import load_dotenv

from ingestion.pdf_loader import PDFLoader
from ingestion.chunker import Chunker
from embeddings.embedder import Embedder
from vectorstore.faiss_store import FaissStore

from agents.planner import PlannerAgent
from agents.retriever import RetrieverAgent
from agents.reasoner import ReasonerAgent
from agents.verifier import VerifierAgent

# Load environment variables
load_dotenv()

st.set_page_config(page_title="Agentic RAG Researcher", layout="wide")

def main():
    st.title("🤖 Autonomous AI Research Agent")
    st.markdown("""
    **Goal-Driven Research with Multi-Agent Orchestration.**
    Upload documents, define a research goal, and watch the agents plan, retrieve, reason, and verify.
    """)

    # Sidebar for Configuration
    with st.sidebar:
        st.header("Configuration")
        api_key = st.text_input("Google Gemini API Key", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
        if not api_key:
            st.warning("Please enter your Google Gemini API Key to proceed.")
            st.markdown("[Get a key here](https://aistudio.google.com/app/apikey)")
            return
        else:
            os.environ["GOOGLE_API_KEY"] = api_key

        st.header("Document Upload")
        uploaded_files = st.file_uploader("Upload PDF Documents", type=["pdf"], accept_multiple_files=True)
        
        process_button = st.button("Process Documents")

    # Session State for agents and data
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = FaissStore()
        st.session_state.embedder = Embedder()
        st.session_state.chunker = Chunker()
        st.session_state.processed_files = []

    # Ingestion Pipeline
    if process_button and uploaded_files:
        with st.spinner("Ingesting documents..."):
            all_chunks = []
            new_files = []
            
            for file in uploaded_files:
                if file.name not in st.session_state.processed_files:
                    # Load PDF
                    st.text(f"Processing {file.name}...")
                    pages = PDFLoader.load_pdf(file, file.name)
                    
                    # Chunk
                    chunks = st.session_state.chunker.chunk_documents(pages)
                    all_chunks.extend(chunks)
                    new_files.append(file.name)
            
            if all_chunks:
                # Embed and Store
                st.text("Generating embeddings & building index...")
                texts = [c.content for c in all_chunks]
                embeddings = st.session_state.embedder.embed_texts(texts)
                st.session_state.vector_store.add_documents(all_chunks, embeddings)
                
                st.session_state.processed_files.extend(new_files)
                st.success(f"Successfully processed {len(new_files)} new files!")
            else:
                st.info("No new files to process.")

    # Research Interface
    if st.session_state.processed_files:
        st.divider()
        st.subheader("Define Research Goal")
        user_goal = st.text_area("What would you like to research?", height=100, 
                                 placeholder="e.g., Analyze the financial risks mentioned in Q3 reports and compare them to Q2.")
        
        start_research = st.button("Start Research Agent")

        if start_research and user_goal:
            # Initialize Agents
            planner = PlannerAgent()
            retriever = RetrieverAgent(st.session_state.vector_store, st.session_state.embedder)
            reasoner = ReasonerAgent()
            verifier = VerifierAgent()

            # --- Step 1: Planning ---
            with st.status("🕵️ Planning Phase", expanded=True) as status:
                st.write("Analyzing goal and generating sub-queries...")
                sub_queries = planner.plan(user_goal)
                st.write(f"**Plan:** Generated {len(sub_queries)} sub-queries:")
                for i, q in enumerate(sub_queries):
                    st.code(f"{i+1}. {q}")
                status.update(label="Planning Complete", state="complete", expanded=False)

            # --- Step 2: Retrieval & Reasoning Loop (Parallelized) ---
            results_container = st.container()
            aggregated_answers = []
            
            import concurrent.futures

            def process_query(query):
                """Helper function to run the pipeline for a single query."""
                # Retrieve
                retrieved_chunks_map = retriever.retrieve([query], k=4)
                chunks = retrieved_chunks_map[query]
                
                if not chunks:
                    return query, "No relevant information found.", []
                
                # Reason
                draft_answer = reasoner.reason(query, chunks)
                
                # Verify
                verified_answer = verifier.verify(draft_answer, chunks)
                return query, verified_answer, chunks

            # Run in parallel
            with st.status("🔍 Researching in Parallel...", expanded=True) as status:
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future_to_query = {executor.submit(process_query, q): q for q in sub_queries}
                    
                    results = []
                    for future in concurrent.futures.as_completed(future_to_query):
                        query = future_to_query[future]
                        try:
                            q, ans, chunks = future.result()
                            results.append((q, ans, chunks))
                            st.write(f"✅ Completed: {q}")
                        except Exception as exc:
                            st.error(f"Query {query} generated an exception: {exc}")
                
                status.update(label="Research Complete", state="complete", expanded=False)

            # Display Results (Sorted by original order)
            # We want to display them in the order of sub_queries
            results_map = {r[0]: r[1] for r in results}
            
            for query in sub_queries:
                if query in results_map:
                    answer = results_map[query]
                    with st.expander(f"Result for: {query}", expanded=True):
                        st.markdown(answer)
                    aggregated_answers.append(f"### Result for: {query}\n{answer}")


            # --- Step 3: Final Output ---
            st.divider()
            st.header("📝 Final Research Report")
            
            final_report = "\n\n".join(aggregated_answers)
            st.markdown(final_report)
            
            with st.expander("View Raw Sources"):
                 # Just showing some debug info or raw chunks could go here
                 st.write("Sources verified during generation.")

    else:
        st.info("Please upload and process documents to verify.")

if __name__ == "__main__":
    main()
