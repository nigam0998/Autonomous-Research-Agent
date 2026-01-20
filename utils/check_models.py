import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    # Try to find it in the environment if not loaded from .env
    # (Since app.py sets it in os.environ, but we are running a separate script)
    # We might need the user to set it or we can try to rely on what was set in previous session if persisted, but env vars don't persist across terminals usually unless set in .env
    pass

# Simple check to see if we can get it from the user or if it's already there
if not api_key:
     print("GOOGLE_API_KEY not found in environment. Please ensure .env has it or export it.")
else:
    genai.configure(api_key=api_key)
    print("Listing available models...")
    try:
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(m.name)
    except Exception as e:
        print(f"Error listing models: {e}")
