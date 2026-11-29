import os

from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://gap:gap@localhost:5432/gap")
GROBID_URL = os.getenv("GROBID_URL", "http://localhost:8070")
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
PROMPT_VERSION = "text-v1"
