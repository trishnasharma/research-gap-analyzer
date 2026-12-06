import json
import os

from ui.run_data import OTHER_TOPIC, run_card, runs_by_topic
from ui.views.landing import card_stats


def _run(root, name, topic, finished, **extra):
    d = root / name
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"topic": topic, "finished": finished, **extra}), encoding="utf-8")
    return d


def test_runs_group_by_topic_newest_first(tmp_path):
    old = _run(tmp_path, "kv-old", "KV cache compression", "2026-12-01T10:00:00")
    new = _run(tmp_path, "kv-new", "kv-cache", "2026-12-04T10:00:00")
    os.utime(old / "summary.json", (2e9, 2e9))            # newer file, older run: "finished" decides
    spec = _run(tmp_path, "spec", "speculative decoding", "2026-12-03T10:00:00")
    odd = _run(tmp_path, "odd", "protein folding", "2026-12-02T10:00:00")
    (tmp_path / "unfinished").mkdir()                     # no summary.json: not a run
    g = runs_by_topic(tmp_path)
    assert g == {"kv-cache": [new, old], "spec-decoding": [spec], OTHER_TOPIC: [odd]}
    assert runs_by_topic(tmp_path / "missing") == {}


def test_card_stats_use_the_latest_run(tmp_path):
    run = _run(tmp_path, "r", "KV cache compression", "2026-12-04T10:00:00", papers_in=50, gap_cards=15,
               usage={"cost_usd": 0.06})
    assert run_card(run)["cost_usd"] == 0.06                 # no usage.jsonl: summary usage
    (run / "usage.jsonl").write_text('{"stage": "extract", "cost_usd": 0.25}\n'
                                     '{"stage": "judge", "cost_usd": 0.05}\n', encoding="utf-8")
    stats = card_stats([run])
    assert stats == {"run": "r", "papers": 50, "gap_cards": 15, "cost_usd": 0.3, "finished": "2026-12-04T10:00:00"}
    assert card_stats([]) is None
