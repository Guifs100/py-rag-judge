import os
import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from google import genai
from google.genai.errors import APIError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_RAG_MODEL = os.getenv("GEMINI_RAG_MODEL", "gemini-3.7-flash")
GEMINI_JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.7-flash")
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))


def get_genai_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
    return genai.Client(api_key=GEMINI_API_KEY)


def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)


class GeminiEmbeddingFunction(EmbeddingFunction):
    def __call__(self, input: Documents) -> Embeddings:
        client = get_genai_client()
        response = client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=list(input),
        )
        return [item.values for item in response.embeddings]


def _is_transient_error(exception: BaseException) -> bool:
    return isinstance(exception, APIError) and exception.code in (500, 502, 503, 504)


@retry(
    retry=retry_if_exception(_is_transient_error),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    stop=stop_after_attempt(2),
    reraise=True,
)
def _call_model(client: genai.Client, model: str, contents: str, config: dict | None = None):
    return client.models.generate_content(
        model=model,
        contents=contents,
        config=config,
    )


def generate_with_retry(client: genai.Client, model: str, contents: str, config: dict | None = None):
    try:
        return _call_model(client=client, model=model, contents=contents, config=config)
    except APIError as error:
        if error.code in (500, 502, 503, 504) and GEMINI_FALLBACK_MODEL and GEMINI_FALLBACK_MODEL != model:
            print(f"[Aviso] Modelo {model} instável ({error.code}). Alternando para {GEMINI_FALLBACK_MODEL}...")
            return _call_model(client=client, model=GEMINI_FALLBACK_MODEL, contents=contents, config=config)
        raise
