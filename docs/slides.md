# Slide 1 — System Architecture (Ingestion → Classification → Parsing → MCP)
- **Goal:** Auto-tag columns (Phone, Company, Country, Date, Other) using values only, then parse Phone→Country/Number and Company→Name/Legal, exposed via CLI & MCP.
- **Flow:**
  1) **Ingest CSV** (headers ignored for semantics).
  2) **Sample values** per column (configurable `--sample`).
  3) **Feature extraction** (`features.py`): digit/letter ratios, length/entropy, regex hits (phone/date), `phonenumbers` parse success, country/legal lookups.
  4) **Heuristic scoring** (`heuristics.py`): deterministic priors (phone/date/country/company signals).
  5) **Model scoring** (`model.joblib`): char 3–5-gram TF‑IDF + logistic regression on synthetic noisy columns (`train_model.py`).
  6) **Blend** (model 30% / heuristics 70%) → class probabilities.
  7) **Select columns**: top phone & company (above threshold).
  8) **Parsing** (`parsers.py`): phone via `phonenumbers` + regex fallback; company via longest legal suffix match.
  9) **Output**: `output.csv` with appended `Country/Number` and `Name/Legal`.
  10) **MCP layer** (`mcp_server.py`): HTTP tools `/files`, `/predict`, `/parse` for ChatGPT/Claude workflows.
- **Artifacts:** `predict.py`, `parser.py`, `model.joblib`, `training-data/`, `tests/`, `docs/`.

# Slide 2 — Model, Heuristics, Metrics, Ops
- **Features (per column, aggregated from cells):** phone/date regex shares, `phonenumbers` parse rate, country match share, legal suffix share, digit/letter ratios, length stats (mean/median/p90), entropy, start-with-`+`, unique ratio.
- **Heuristics:** deterministic boosts when signals are high (e.g., country >50%, legal >35%, date regex >50%, phone parse >40%); tiny floor for `other`. Favor heuristics for stability on noisy data.
- **Model:** TF‑IDF (char 3–5-grams, 50k max features) + logistic regression; trained on synthetic columns (100 cols/class, ~80 rows/col, 10% noise injection). Blended with heuristics (weight 0.3).
- **Parsing rules:** Phone → `phonenumbers` region/national_number else regex clean; Company → longest legal suffix split (multi-word aware), title-case name for display.
- **Quality/metrics:** Synthetic validation F1 per class = 1.0 (optimistic); real-world robustness comes from heuristic blend + parse-rate signals. Unit tests cover features/parsers/blend; manual sanity via CLIs and MCP calls.
- **Ops/runbook:** `pip install -r requirements.txt`; `python train_model.py`; classify `predict.py --input ...`; parse `parser.py --input ...`; tests `pytest`; server `uvicorn mcp_server:app --reload --port 8000`; API: GET `/files`, GET `/predict`, POST `/parse`.
