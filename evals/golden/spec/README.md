# Speculative decoding answer key (drafts)

Five papers from the speculative decoding corpus (`data/seed_ids_spec.txt`), drafted on 2026-12-06 for
hand labeling: Leviathan et al. (2211.17192), SpecInfer (2305.09781), Medusa (2401.10774), EAGLE
(2401.15077) and Lookahead decoding (2402.02057).

- Drafted from the parsed paper text only, never from pipeline output (they are held out). Every quote is
  checked against `data/topics/spec-decoding/parsed`.
- `status` is `draft`, so nothing is scored yet. To review a file: check each item against the PDF
  (rules in `evals/LABELING_GUIDE.md`), fix or delete items, set `assigned_to`, `annotator` and
  `status: "reviewed"`.
- The architecture block only names the main target model. The KV fields don't apply to this topic.

Check the files:

    python -m evals.run_eval --check-golden --golden evals/golden/spec --parsed data/topics/spec-decoding/parsed

They are in their own folder so the KV-cache scoring (`evals/golden/*.json`) does not pick them up.
