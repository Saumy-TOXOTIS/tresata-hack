# Tresata Hack Solution (WIP)

This repository implements the IIT Madras hack tasks:
- **Semantic classification** of data columns into Phone Number, Company Name, Country, Date, or Other.
- **Parsing** for Phone (Country, Number) and Company (Name, Legal).
- **MCP connector** to expose the tools to ChatGPT/Claude.

## Structure
- `training-data/` – provided data (companies, dates, phones, countries, legal suffixes).
- `src/semantics/` – feature extraction, heuristics, and parsing helpers.
- `predict.py` – CLI to classify a specified column in a CSV.
- `parser.py` – CLI to classify columns and parse phone/company into structured fields.
- `docs/design.md` – detailed design, thresholds, and validation plan.

## Quick Start (planned)
1) Install dependencies: `pip install -r requirements.txt`
2) Classify a column: `python predict.py --input path/to/file.csv --column colname`
3) Parse a file: `python parser.py --input path/to/file.csv`
4) Train/update model (optional): `python train_model.py --output model.joblib`
5) Run tests: `pytest`
6) Run MCP server: `uvicorn mcp_server:app --reload --port 8000`

## Status
- Design and data profiling completed.
- Core feature/heuristic/parsing modules working.
- Baseline char n-gram model can be trained via `python train_model.py --output model.joblib` (synthetic columns with noise); inference blends model+heuristics (model weight 0.3 by default).
- MCP FastAPI wrapper added (`mcp_server.py`); exposes list/predict/parse endpoints.
