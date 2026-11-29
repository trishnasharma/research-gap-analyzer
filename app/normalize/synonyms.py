"""Merge different names for the same entity (MQA == multi-query attention).

Owner: Person A. See docs/WORKFLOW.md.
"""
def canonicalize(name: str, entity_type: str) -> str:
    """Synonym table first, then embedding similarity for unknown names."""
    return name.strip()
