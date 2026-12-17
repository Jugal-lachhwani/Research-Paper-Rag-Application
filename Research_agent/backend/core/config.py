from dataclasses import dataclass
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parents[2]  # Research_agent/
PROJECT_ROOT = BASE_DIR.parent  # repo root, where .env lives
CHECKPOINT_DB_PATH = Path(os.getenv("CHECKPOINT_DB_PATH", BASE_DIR / "checkpoints.sqlite"))


def load_environment() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")

        if key and key not in os.environ:
            os.environ[key] = value


load_environment()

@dataclass
class qdrant:
    PORT = int(os.getenv("QDRANT_PORT", "6333"))
    HOST = os.getenv("QDRANT_HOST", "localhost")
    IMAGE_COLLECTION_NAME = "research_paper_image_v6"
    TEXT_COLLECTION_NAME = "research_papers_text_v5"
    FUSION_METHOD = "Weighted_Fusion"
    ALPHA_VALUE = 0.4
    SEARCH_LIMIT = 10
    FINAL_DOC_LIMIT = 5

@dataclass
class vlm_model:
    VLM_MODEl = os.getenv("OPENAI_LLM_MODEL", "gpt-5.6-luna")

@dataclass
class embedding_model:
    dense_text_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    dense_dimensions = 1024  # keeps the Qdrant collection / Redis index at 1024-d
    sparse_text_model = "Qdrant/bm25"
    image_model = "google/siglip-base-patch16-512"


@dataclass
class small_llm_config:
    MODEL_NAME = os.getenv("OPENAI_LLM_MODEL", "gpt-5.6-luna")


@dataclass
class app_config:
    APP_NAME = "Research Paper RAG Agent"
    SUMMARY_TOKEN_LIMIT = 50000


    
