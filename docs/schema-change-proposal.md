# Schema change proposal: topic facets

*Proposed 2026-12-03 by Person C. **Approved and applied 2026-12-05** (schema 1.1, branch `integration`). The applied types are richer than the sketch below: `FacetSpec` has `value_type`, `unit` and `allowed_values` as `FacetValue`s with supporting paper ids, and `PaperFacets` keeps a `dropped` log. See `app/schemas.py`.*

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

- Bump `SCHEMA_VERSION` (done: 1.0 → 1.1, since B's work had already moved it to 1.0).
- Add `fixtures/topic_schema_kv.json` and `fixtures/paper_facets_kv.json` (the 6 KV papers).
- Add loaders in `app/fixtures.py` and a test in `tests/test_schemas.py`.
