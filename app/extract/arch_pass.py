"""Pass 2: method section + hyperparameter table + architecture figure -> ArchitectureGraph.

Owner: Person B. See docs/WORKFLOW.md.
"""
from app.schemas import ArchitectureGraph, ParsedPaper


def run(paper: ParsedPaper, provider) -> ArchitectureGraph:
    """Send the figure as an image block plus the method text; output ArchitectureExtraction."""
    raise NotImplementedError


def count_params(graph: ArchitectureGraph) -> int | None:
    """Rebuild a skeleton from node params and count parameters; compare to reported_param_count."""
    raise NotImplementedError
