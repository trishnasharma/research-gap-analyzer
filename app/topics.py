"""Research topics the analyzer knows (owner: Person C).

One entry per topic. The pipeline reads the prompt wording and KV switch from here, the dashboard
reads name/description for the landing page, and `find_topic` maps a run's summary.json "topic"
string back to its entry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Topic:
    slug: str                    # folder-safe id: data/topics/<slug>/, seed file, run names
    name: str                    # shown on the landing page; also the default --topic string
    description: str             # one sentence for the landing page and prompts
    field_phrase: str            # fills "one research paper on <field_phrase>" in extraction prompts
    aliases: tuple[str, ...] = ()            # other --topic strings that mean this topic
    kv_profile: bool = False                 # extract KVMethodProfile (paper.kv) for this topic
    seed_axes: tuple[str, ...] = ()          # starting comparison axes suggested to the schema agent
    parsed_dir: Optional[str] = None         # default --parsed-dir for this topic's corpus
    seed_file: Optional[str] = None


TOPICS: dict[str, Topic] = {t.slug: t for t in [
    Topic(slug="kv-cache", name="KV cache compression",
          description="Shrinking the key-value cache that LLMs keep during generation, so long contexts fit in memory.",
          field_phrase="KV-cache compression / efficient LLM inference",
          aliases=("KV cache compression", "kv-cache compression", "KV-cache compression"),
          kv_profile=True,
          seed_axes=("what is compressed (token, head, layer, channel)",
                     "how (eviction, quantization, merging, low-rank)", "when (prefill, decode)"),
          parsed_dir="data/parsed", seed_file="data/seed_ids.txt"),
    Topic(slug="spec-decoding", name="Speculative decoding",
          description="Speeding up LLM generation by drafting several tokens cheaply and verifying them in one pass.",
          field_phrase="speculative decoding / fast LLM inference",
          aliases=("speculative decoding", "Speculative decoding for LLM inference"),
          seed_axes=("how drafts are made (separate model, extra heads, retrieval / n-gram, self-draft)",
                     "how drafts are verified (chain, tree)", "training needed (none, distilled drafter, trained heads)"),
          parsed_dir="data/topics/spec-decoding/parsed", seed_file="data/seed_ids_spec.txt"),
]}


def find_topic(topic: Optional[str]) -> Optional[Topic]:
    """The entry for a slug, name or alias (case and spacing ignored); None for unknown topics."""
    if not topic:
        return None
    norm = lambda s: " ".join(s.lower().replace("-", " ").split())
    want = norm(topic)
    for t in TOPICS.values():
        if want in {norm(t.slug), norm(t.name), *map(norm, t.aliases)}:
            return t
    return None
