# Schema change proposal: topic facets

*Proposed 2026-12-03 by Person C. Needs B's approval (B owns `app/schemas.py`). Not applied yet.*

## Why

The autonomous pipeline ([agent-design.md](agent-design.md)) has a schema agent that picks the comparison
axes for a topic (for KV cache: technique family, granularity, base model, max context, phase). Those
axes change per topic, so they can't be fixed fields on `PaperRecord`.

## Proposal: add types, change none

No existing field is renamed or removed, so nobody's code breaks.

```python
class FacetSpec(BaseModel):
    name: str                                   # e.g. "technique_family"
    description: str
    allowed_values: list[str] = []              # empty = free text
    multi: bool = True                          # several values per paper allowed

class TopicSchema(BaseModel):
    topic: str
    facets: list[FacetSpec]

class PaperFacets(BaseModel):
    paper_id: str
    facets: dict[str, list[Item]] = {}          # facet name -> values, each with evidence
```

Also proposed, on `Item`: `confidence: Literal["high", "low"] = "high"`, set to `low` by the verifier when
two models disagree. It has a default, so existing fixtures stay valid.

## If approved

- Bump `SCHEMA_VERSION` to `0.2`.
- Add `fixtures/topic_schema_kv.json` and `fixtures/paper_facets_kv.json` (the 6 KV papers).
- Add loaders in `app/fixtures.py` and a test in `tests/test_schemas.py`.
