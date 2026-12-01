import os
import chromadb
from google import genai

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

def get_genai_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise ValueError("A variável GEMINI_API_KEY não está definida.")
    return genai.Client(api_key=GEMINI_API_KEY)

def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
