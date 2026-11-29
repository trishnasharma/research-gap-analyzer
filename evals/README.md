# Evals (owner: Person C)

| Eval | Input | Metric |
|------|-------|--------|
| `test_extraction.py` | `golden/*.json`: 15–20 hand-labeled PaperRecords | field-level precision / recall / F1 |
| `test_arch.py` | Hugging Face `config.json` for open models | component match, parameter-count error % |
| `test_quotes.py` | pipeline output | % of items whose quote is grounded |
| verification | hand-checked sample of empty cells | precision of each label |
| peer study | gap cards vs. single-prompt baseline | ratings: plausibility, usefulness, specificity, evidence |

CI fails if extraction F1 or grounded-quote % drops below the thresholds in `thresholds.json` (add once a baseline exists).
