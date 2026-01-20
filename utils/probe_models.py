import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

candidates = [
    "gemini-3-flash-preview",
    "models/gemini-3-flash-preview",
    "gemini-3-pro-image-preview",
    "models/gemini-3-pro-image-preview",
    "models/gemini-1.5-flash"
]

print("Probing models...")
for model_name in candidates:
    try:
        print(f"Testing {model_name}...", end=" ")
        model = genai.GenerativeModel(model_name)
        response = model.generate_content("Hello")
        print(f"✅ SUCCESS! Response: {response.text}")
        # If success, we can break or list all working ones
    except Exception as e:
        print(f"❌ FAILED. Error: {e}")
