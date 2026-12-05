import os

from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://gap:gap@localhost:5432/gap")
GROBID_URL = os.getenv("GROBID_URL", "http://localhost:8070")
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
PROMPT_VERSION = "text-v1"   # KV prompt is unchanged; other topics record "text-v1+<slug>" (text_pass.prompt_version)

# Model per pipeline role, per run tier (`python -m app.orchestrator --tier dev|final`).
# dev:   cheap Haiku for every development / base run.
# final: Sonnet for the run whose numbers go in the report.
# Rules: the judge never grades its own model's work, and the verifier's second opinion
# comes from a different (cheaper) model than the extractor in the final run.
DEV_MODEL = os.getenv("DEV_MODEL", "claude-haiku-5-5")
FINAL_MODEL = os.getenv("FINAL_MODEL", "claude-sonnet-5-5")
MODEL_TIERS = {
    "dev": {"extract": DEV_MODEL, "verify": DEV_MODEL, "schema": DEV_MODEL,
            "synthesize": DEV_MODEL, "judge": FINAL_MODEL},
    "final": {"extract": FINAL_MODEL, "verify": DEV_MODEL, "schema": FINAL_MODEL,
              "synthesize": FINAL_MODEL, "judge": os.getenv("FINAL_JUDGE_MODEL", "claude-opus-5-5")},
}
