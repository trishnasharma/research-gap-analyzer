# Troubleshooting

Find the message you see, then try the fix. Run commands from the repository root with the virtual environment active.

## Installing

| What you see | Why | Fix |
|---|---|---|
| `File "setup.py" or "setup.cfg" not found` | pip is too old for this project | `python -m pip install --upgrade pip`, then install again |
| `running scripts is disabled on this system` (PowerShell) | Windows blocks the activate script | `Set-ExecutionPolicy -Scope Process Bypass`, then activate again. This affects only the current window |
| `No module named streamlit` (or `pytest`, `pydantic`) | The virtual environment is not active, or the install did not finish | Activate it, then run `pip install -e ".[dev]"` |
| `requires a different Python` | Python is older than 3.10 | Install Python 3.10 or newer and create the virtual environment again |

## Dashboard

| What you see | Why | Fix |
|---|---|---|
| `Port 8501 is not available` | Another program, often an older dashboard, is using the port | `streamlit run ui/streamlit_app.py --server.port 8502` |
| Old content or a `TypeError` after a `git pull` | The running dashboard still has the old code in memory | Stop it with Ctrl+C and start it again |
| A new run is missing | The list has not refreshed, or the run did not finish | Open the topic and click **Reload runs** in the sidebar, and check that `data/runs/<run-id>/summary.json` exists |
| The 3D view says numbers are missing | The paper and the saved model configs do not give enough detail to draw it | Nothing to fix; pick another technique |

## Running the pipeline on real papers

The saved runs in `results/` do not need any of this.

| What you see | Why | Fix |
|---|---|---|
| `Could not resolve authentication method` | No API key was found | Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` |
| `0 cards` and `0` papers in | The parsed papers folder is empty | Run `python -m app.ingest.run` first |
| `was run with tier 'dev' ... this run uses tier 'final'` | One run folder cannot mix models | Use a new `--run-id` |
| `GROBID is not answering` | The optional PDF parser is not running | Nothing to fix; the built-in parser is used instead |
| `PDF download failed` | arXiv did not respond for some papers | Run the same command again |
| The run stopped partway | Network or API error | Run the same command with the same `--run-id`; finished steps are not repeated or paid for again |

## Tests

`3 skipped` is normal: those tests need a Postgres database, which the pipeline and dashboard do not use.

To check the install without a key or network access, run:

```bash
python -m app.orchestrator --fixtures --run-id offline-demo
```
