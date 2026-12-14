# Evals (owner: Person C)

| Eval | Compares | Metric |
|------|----------|--------|
| Extraction (`run_eval.py`, `metrics.py`) | Extracted facts vs. 8 KV cache papers in `golden/`, labels drafted by Claude and reviewed by hand ([labeling guide](LABELING_GUIDE.md)) | precision, recall and F1 per field |
| Paraphrase-aware extraction (`semantic_match.py`) | The same facts, counting different wordings of one statement as a match | F1 per field |
| Architecture (`run_folder_eval.py`) | Base models and their numbers vs. our labels and the Hugging Face configs in `hf_configs.json` | share that match |
| Quotes (`app/extract/quote_check.py`) | Each fact's quote vs. the paper's text | % of quotes found |
| Gap cards (`app/judge.py`) | Each card vs. its quotes, rated by a different model | supported / partly / unsupported |

`golden/spec/` holds unreviewed draft labels for speculative decoding. They are not used in any score.

Every pipeline run is scored when it finishes. The scores are saved in the run's `evals.json` and shown in the
dashboard's **Results** tab; the saved runs are in `results/`.

## Run

```
python -m evals.run_eval        # architecture accuracy on sample data: free, offline
```

Tests for the metrics are in `tests/test_metrics.py`, `tests/test_semantic_match.py` and `tests/test_run_folder_eval.py`.
