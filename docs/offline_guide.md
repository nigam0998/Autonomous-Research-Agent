# 🌍 How to Run Physically Offline (No Internet)

You can run this entire project **offline** using your own local AI brain. This guarantees:
- **Maximum Privacy**: Your data never leaves your laptop.
- **Zero Cost**: No API keys required.
- **Independence**: Works without wifi.

## 🛠️ Prerequisites

1.  **Hardware**: A laptop with at least 8GB RAM (16GB recommended). A GPU (NVIDIA) is a plus but not required.
2.  **Software**: 
    - [Ollama](https://ollama.com/) (The easiest way to run local models).
    - Python environment (which you already have).

## 🚀 Step-by-Step Setup

### 1. Install & Run Ollama
1.  Download and install **Ollama** from [ollama.com](https://ollama.com).
2.  Open your terminal and pull a capable model (e.g., `llama3` or `mistral`):
    ```bash
    ollama pull llama3
    ```
3.  Start the Ollama server (it usually runs automatically in the background).

### 2. Install Python Integration
You need the LangChain integration for Ollama:
```bash
pip install langchain-ollama
```

### 3. Update the Code
You only need to change **one line** in the agent files (`planner.py`, `reasoner.py`, `verifier.py`).

**Change this:**
```python
from langchain_google_genai import ChatGoogleGenerativeAI
...
self.llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")
```

**To this:**
```python
from langchain_ollama import ChatOllama
...
self.llm = ChatOllama(model="llama3")
```

### 4. Run the App
```bash
streamlit run app.py
```
No API key needed! The app will now route all intelligence through your local `llama3` model.

## ⚡ Performance Note
Local models depend on your hardware. 
- **M1/M2/M3 Mac / NVIDIA GPU**: Fast (seconds).
- **CPU only**: Slower (might take 10-20s per step).

For accuracy closer to Gemini/GPT-4, use `ollama pull llama3:8b` or larger models if your RAM permits.

## ❓ FAQ: Installing on D: or E: Drive

Ollama installs to your user folder by default, which can fill up your C: drive. 

### Option 1: Move the Models (Recommended)
Models take up the most space (GBs). You can keep the app on C: but store models on D:.
1.  **Close Ollama** from the taskbar (Right-click icon -> Quit).
2.  Open **Settings** -> **System** -> **About** -> **Advanced system settings**.
3.  Click **Environment Variables**.
4.  Under **User variables**, click **New**:
    - **Variable name**: `OLLAMA_MODELS`
    - **Variable value**: `D:\ollama_models` (or your preferred path).
5.  Click **OK** and restart Ollama.
6.  Your new models will now save to D:.

### ❌ The Installer Forces C: Drive?
Yes, the Ollama installer is known to ignore custom paths and force installation to `AppData` on C:. 
**However, the App is small (<500MB).** The real space consumer is the **Models (GBs)**.

**The Fix:**
You can force Ollama to store all those heavy models on D: or E: drive.

**Easy Method (Script)**:
1.  Run the `set_ollama_path.ps1` script included in this project.
2.  Enter your desired drive letter (e.g., `D`).
3.  Restart Ollama.

**Manual Method**:
See "Option 1" above. This is the official and most reliable way to save space.

### 💾 Can I use a Pen Drive / USB?
**Yes, for the Models!**
You can't easily install the *App* on a USB (it needs Windows system files), but you **CAN** store the heavy models on it.

1.  **Plug in your Pen Drive** (e.g., Drive `F:`).
2.  Create a folder: `F:\ollama_models`.
3.  Set the Environment Variable `OLLAMA_MODELS` to `F:\ollama_models`.
4.  **Warning**: USB drives are slower than your laptop data. Loading a model might take 10-20 seconds longer, but once loaded, it runs fast!

