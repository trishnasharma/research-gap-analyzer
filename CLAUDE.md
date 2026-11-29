# Notes for AI coding assistants

- Python 3.10+. Data types live in `app/schemas.py`; do not change them without updating `fixtures/` and `SCHEMA_VERSION`.
- All LLM calls go through `app/providers/` (never call an SDK directly from pipeline code).
- Every extracted item needs `evidence.quote`; `app/extract/quote_check.py` verifies quotes against the source text.
- Keep modules runnable on `fixtures/` without API keys. Tests must pass with no network access.
- Run `pytest -q` before committing.
