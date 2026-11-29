# How we work (async-first)

We work **asynchronously**. That's possible because the modules only meet at agreed **contracts**, and every module can run on sample data before the others exist.

## 1. Contracts (agreed at kickoff, then frozen)
- `app/schemas.py`: data passed between steps
- `app/db/init.sql`: database tables
- `fixtures/`: sample data in those formats, so the dashboard, evals and gap engine work **before** ingest and extraction are done

Changing a contract = a PR that bumps `SCHEMA_VERSION`, updates `fixtures/`, and tags **all three** of us. Everything else, you own.

## 2. Ownership
| Person | Owns (folders) | Depends on | Others depend on them for |
|--------|---------------|-----------|---------------------------|
| **A: Data & Verification** | `app/ingest/`, `app/parse/`, `app/normalize/`, `app/analyze/verify_cells.py`, `app/analyze/contradictions.py` | nothing | `ParsedPaper` for B (use fixtures until ready) |
| **B: Extraction & Gap Engine** | `app/extract/`, `app/providers/`, `app/analyze/coverage.py`, `app/synthesize/` | A's `ParsedPaper` (or hand-made samples) | `PaperRecord`, `ArchitectureGraph`, `GapCard` for C |
| **C: Evals & Dashboard** | `evals/`, `ui/`, `.github/workflows/` | fixtures now, real outputs later | results tables + demo |

## 3. Daily loop (no meetings needed)
1. Pick an issue from the GitHub Project board (columns: Todo / In progress / Review / Done). Assign yourself.
2. Branch: `a/semantic-scholar-search`, `b/text-pass`, `c/heatmap`.
3. Small PRs (under ~300 lines). CI must be green. **One** teammate reviews within 24h. Squash merge.
4. **Async standup**: by 10 pm, post 3 lines in our Notion/WhatsApp thread: *done · next · blocked*.
5. Blocked on someone? Mock their output with fixtures and keep going. Don't wait.

## 4. The only syncs (short, scheduled)
| When | Length | Purpose |
|------|--------|---------|
| Fri 11/21 | 30 min | Kickoff: topic + seed papers, review schemas, assign issues |
| Sat 11/29 | 30 min | Integration: run the full pipeline end to end on real papers together, fix the seams |
| Wed 12/3 | 45 min | Demo rehearsal + report pass |

## 5. Showing progress
- The dashboard runs on fixtures from day 1. Every UI PR includes a screenshot.
- `README.md` milestone table is updated when a milestone lands.
- Each person keeps a short `docs/notes/<initial>.md` log of what broke and what was tried (feeds the report's "what went wrong" section and your interview stories).

## 6. Secrets and costs
- Never commit `.env`. Each person uses their own API key, or a shared key with a spend limit.
- Develop on 3–5 papers. Full 50-paper runs go through the Batch API (50% cheaper).
