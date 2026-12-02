from app.ingest import run
from app.schemas import PaperMeta


def test_read_seed_ids(tmp_path):
    seeds = tmp_path / "seed_ids.txt"
    seeds.write_text("# survey refs\narxiv:2401.00001  # first\n\n2401.00002\narxiv:2401.00001\n", encoding="utf-8")
    assert run.read_seed_ids(seeds) == ["arxiv:2401.00001", "2401.00002"]


def test_parse_one_uses_abstract_when_there_is_no_pdf(tmp_path):
    meta = PaperMeta(paper_id="s2:x", title="T", abstract="Only the abstract.", abstract_only=True)
    parsed = run.parse_one(meta, tmp_path)
    assert parsed.sections == {"abstract": "Only the abstract."} and parsed.figure_paths == []
