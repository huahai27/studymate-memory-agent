from pathlib import Path
from dotenv import load_dotenv
import os

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
PROMPTS_DIR = BASE_DIR / "prompts"
DB_PATH = DATA_DIR / "studymate.db"
CHROMA_DIR = DATA_DIR / "chroma_db"
MODEL_CACHE_DIR = DATA_DIR / "model_cache"

load_dotenv(BASE_DIR / ".env")

# Keep model downloads inside the project directory. This avoids permission
# problems on Windows machines where the default user-level Hugging Face cache
# is locked down by policy or another process.
os.environ.setdefault("HF_HOME", str(MODEL_CACHE_DIR / "huggingface"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(MODEL_CACHE_DIR / "sentence_transformers"))

# DeepSeek exposes an OpenAI-compatible Chat Completions API. Keep the
# OPENAI_* names for compatibility with other providers, while also accepting
# DEEPSEEK_API_KEY as the preferred key name for this project.
OPENAI_API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "deepseek-v4-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
DEFAULT_USER_ID = os.getenv("DEFAULT_USER_ID", "demo_student")

for path in (DATA_DIR, OUTPUTS_DIR, OUTPUTS_DIR / "screenshots", MODEL_CACHE_DIR):
    path.mkdir(parents=True, exist_ok=True)
