"""Pass 1: LLM reads one paper and returns a PaperRecord (structured JSON, quote-checked).

Owner: Person B. See docs/WORKFLOW.md.
Bump app.config.PROMPT_VERSION whenever SYSTEM or the section selection changes (the cache keys on it).
"""
import json
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from app.config import PROMPT_VERSION
from app.extract.quote_check import check_record
from app.providers.base import LLMProvider
from app.schemas import SCHEMA_VERSION, PaperExtraction, PaperRecord, ParsedPaper

SYSTEM = (
    "You extract structured facts from ONE research paper on KV-cache compression / efficient LLM inference.\n"
    "Rules:\n"
    "- Only include items the paper itself states. Never use outside knowledge.\n"
    "- For every item, copy ONE exact, contiguous sentence from the paper into evidence.quote (verbatim, "
    "no paraphrase) and name its section in evidence.section.\n"
    "- Return an empty list when the paper does not state something. Do not guess.\n"
    "- datasets: only benchmarks the paper's OWN experiments use. Ignore benchmarks that only appear in related work.\n"
    "- methods: the techniques the paper proposes or evaluates, using the paper's own names.\n"
    "- limitations / future_work: only what the AUTHORS say about their own work.\n"
    "- kv: technique_family, granularity, training_free, compression_ratio, base_models (with quotes), "
    "max_context_tested (int, tokens) and phase, only if stated."
)

MAX_CHARS = 150_000
EXTRACTIONS_DIR = Path("data/extractions")


def _text(paper: ParsedPaper) -> str:
    return "\n\n".join(f"## {name}\n{body}" for name, body in paper.sections.items())


def run(paper: ParsedPaper, provider: LLMProvider, *, abstract_only: bool = False, effort: str = "low",
        max_attempts: int = 3, out_dir: Optional[Path] = EXTRACTIONS_DIR) -> PaperRecord:
    text = _text(paper)
    prompt = ("NOTE: only the abstract is available; extract only what it states.\n\n" if abstract_only else "")
    prompt += f"Paper id: {paper.paper_id}\n\n{text[:MAX_CHARS]}"
    last: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            extraction, usage = provider.extract(SYSTEM, prompt, PaperExtraction, effort=effort)
            break
        except (ValidationError, ValueError) as e:  # malformed structured output: retry
            last = e
    else:
        raise RuntimeError(f"{paper.paper_id}: no valid extraction after {max_attempts} attempts: {last}")

    cleaned, stats = check_record(extraction, text)
    record = PaperRecord(
        paper_id=paper.paper_id, abstract_only=abstract_only, **cleaned.model_dump(),
        model=usage.model, prompt_version=PROMPT_VERSION, schema_version=SCHEMA_VERSION,
        grounded_pct=stats["grounded_pct"], dropped_ungrounded=stats["dropped"],
    )
    print(f"[extract] {paper.paper_id}: grounded {stats['grounded_pct']}% (dropped {stats['dropped']}) "
          f"tokens={usage.input_tokens}+{usage.output_tokens} cost={usage.cost_usd} {usage.latency_ms}ms")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{paper.paper_id.replace(':', '_')}.json").write_text(record.model_dump_json(indent=2))
    return record


def load_records(directory: Path = EXTRACTIONS_DIR) -> list[PaperRecord]:
    return [PaperRecord.model_validate_json(p.read_text()) for p in sorted(Path(directory).glob("*.json"))]


def load_parsed(path: Path) -> ParsedPaper:
    """A's data/parsed/<id>.json, or a plain .txt dump (B3 quick path) treated as one 'full_text' section."""
    path = Path(path)
    if path.suffix == ".txt":
        return ParsedPaper(paper_id=path.stem, sections={"full_text": path.read_text()})
    return ParsedPaper.model_validate(json.loads(path.read_text()))
