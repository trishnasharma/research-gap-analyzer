-- Storage contract. Change via PR only (see docs/WORKFLOW.md).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE papers (
  paper_id      TEXT PRIMARY KEY,           -- e.g. "arxiv:2306.14048" or "s2:<id>"
  title         TEXT NOT NULL,
  year          INT,
  venue         TEXT,
  arxiv_id      TEXT,
  s2_id         TEXT,
  abstract      TEXT,
  pdf_hash      TEXT,
  abstract_only BOOLEAN NOT NULL DEFAULT FALSE,
  embedding     vector(768)                 -- SPECTER2
);

CREATE TABLE sections (
  paper_id     TEXT REFERENCES papers(paper_id),
  section_name TEXT NOT NULL,
  text         TEXT NOT NULL,
  embedding    vector(768),
  PRIMARY KEY (paper_id, section_name)
);

-- One row per LLM pass. Re-runs with the same key are skipped (extract-once cache).
CREATE TABLE extractions (
  paper_id       TEXT REFERENCES papers(paper_id),
  pass           TEXT NOT NULL CHECK (pass IN ('text', 'arch')),
  model          TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  schema_version TEXT NOT NULL,
  output         JSONB NOT NULL,
  input_tokens   INT,
  output_tokens  INT,
  cost_usd       NUMERIC(10, 5),
  latency_ms     INT,
  created_at     TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (paper_id, pass, model, prompt_version, schema_version)
);

CREATE TABLE entities (
  entity_id      SERIAL PRIMARY KEY,
  type           TEXT NOT NULL CHECK (type IN ('method', 'dataset', 'task', 'metric', 'component')),
  canonical_name TEXT NOT NULL,
  aliases        TEXT[] NOT NULL DEFAULT '{}',
  UNIQUE (type, canonical_name)
);

CREATE TABLE paper_entities (
  paper_id  TEXT REFERENCES papers(paper_id),
  entity_id INT REFERENCES entities(entity_id),
  role      TEXT NOT NULL,                  -- 'method' | 'dataset' | 'task' | ...
  quote     TEXT,
  section   TEXT,
  verified  BOOLEAN,
  PRIMARY KEY (paper_id, entity_id, role)
);

CREATE TABLE arch_graphs (
  paper_id             TEXT PRIMARY KEY REFERENCES papers(paper_id),
  graph                JSONB NOT NULL,
  param_count_computed BIGINT,
  param_count_reported BIGINT
);

CREATE TABLE verifications (
  method_id  INT REFERENCES entities(entity_id),
  dataset_id INT REFERENCES entities(entity_id),
  query_used TEXT NOT NULL,
  hits       JSONB NOT NULL DEFAULT '[]',
  label      TEXT NOT NULL CHECK (label IN ('confirmed_empty', 'retrieval_miss', 'closed_later')),
  checked_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE runs (
  run_id     SERIAL PRIMARY KEY,
  topic      TEXT,
  paper_ids  TEXT[],
  model      TEXT,
  total_cost NUMERIC(10, 4),
  total_ms   INT,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE gap_cards (
  gap_id      SERIAL PRIMARY KEY,
  run_id      INT REFERENCES runs(run_id),
  card        JSONB NOT NULL               -- a GapCard (app/schemas.py)
);
