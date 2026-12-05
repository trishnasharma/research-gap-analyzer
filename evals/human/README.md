# Human checks (done once, for the report)

Tools: `python -m evals.human_checks ...` (see the module docstring). Worked examples in `examples/`
use made-up claims and `dummy:` ids; they show the format, not results.

## 1. Judge vs. human (about 30 gap cards)

**Question:** when the automatic judge says a gap card is supported / partly / unsupported by its
quotes, would a person say the same? If they agree, the judge can stand in for a human on every run.

1. After a run: `python -m evals.human_checks judge-sheet data/runs/<run>` writes
   `data/runs/<run>/human/judge_sheet.csv` with up to 30 cards (claim + quotes, **not** the judge's verdict).
2. A person (you or a teammate who didn't tune the judge prompt) fills `your_verdict` for each row:
   - **supported**: every part of the claim follows from the quotes
   - **partly**: the core is backed, but the claim adds something no quote states (a number, a cause, a model)
   - **unsupported**: the quotes don't back it, or contradict it

   See `examples/judge_sheet_filled.csv`: gap-07 is *unsupported* because "because they lose rare
   tokens" appears in no quote.
3. `python -m evals.human_checks judge-agreement data/runs/<run> <filled.csv>` prints agreement and
   Cohen's kappa. Report it as: "the judge agreed with a human on 26 of 30 cards (87%, κ = 0.74)".
   κ above 0.6 is usually read as substantial agreement.

About 30–45 minutes for one person.

## 2. Peer ratings: our gap cards vs. the single-prompt baseline

**Question (the project's research question):** given the same papers, are structured-pipeline gap
cards more useful, specific and better evidenced than what one prompt over the abstracts produces?

1. `python -m evals.human_checks peer-form data/runs/<run> --per-system 8` writes `peer_form.csv`
   (16 gaps, shuffled, ids G01–G16) and `peer_key.json` (which id came from which system). Keep the key
   to yourself.
2. Send the form to **5+ raters** (classmates who know some ML; not the three of us). Each scores every
   gap 1–5 on:
   - **usefulness**: would this help someone choose a research project?
   - **specificity**: is it concrete enough to design an experiment from?
   - **evidence**: does the support shown justify the claim?

   See `examples/peer_form_filled.csv`: G02 ("more work is needed on long-context efficiency") is the
   kind of vague gap a single prompt tends to produce, scored 2/1/1.
3. `python -m evals.human_checks peer-score peer_key.json rater1.csv rater2.csv ...` prints the mean per
   system and criterion and how many raters preferred ours. Report it as a table:
   ours vs. baseline on each criterion, with the number of raters.

Note: the form shows the support each system gives (our quotes, the baseline's one-line reason), so
raters can tell the formats apart. That's unavoidable for the evidence question; say so in the report.
About 15 minutes per rater; a Google Form with the same columns works too.
