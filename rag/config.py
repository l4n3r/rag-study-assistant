import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Documents"
CHROMA_DIR = ROOT / "storage" / "chroma"
OLLAMA_URL = "http://localhost:11434"
LLM_MODEL = "llama3.2:3b"
EMBEDDING_MODEL = "nomic-embed-text"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K = 3
MAX_DISTANCE = 1.0
ABSTENTION = "I don't know based on the provided documents."


def _load_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
]
_env_model = os.getenv("GEMINI_MODEL", "").strip()
if _env_model and _env_model not in GEMINI_MODELS:
    GEMINI_MODELS.insert(0, _env_model)
GEMINI_MODEL = _env_model or GEMINI_MODELS[0]