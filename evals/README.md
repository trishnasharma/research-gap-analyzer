# Evals (owner: Person C)

| Eval | Input | Metric |
|------|-------|--------|
| `metrics.py` + `run_eval.py` | `golden/*.json`: 15–20 hand-labeled PaperRecords ([labeling guide](LABELING_GUIDE.md)) | field-level precision / recall / F1 (normalized exact match; fuzzy for free text) |
| `metrics.arch_accuracy_all` | Hugging Face `config.json` values in `hf_configs.json` | share of base-model numbers that match |
| `test_quotes.py` | pipeline output | % of items whose quote is grounded |
| verification | hand-checked sample of empty cells | precision of each label |
| peer study | gap cards vs. single-prompt baseline | ratings: plausibility, usefulness, specificity, evidence |

CI fails if extraction F1 or grounded-quote % drops below the thresholds in `thresholds.json` (add once a baseline exists).

## Run

```
python -m evals.run_eval --check-golden          # validate golden files
python -m evals.run_eval                         # architecture accuracy on fixtures/arch_graphs_kv.json
python -m evals.run_eval --pred data/extractions/ [--fuzzy on|off] [--skip-needs-review]
```

Tests for the metrics live in `tests/test_metrics.py` and use fixtures only.
