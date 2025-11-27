# MCP Layer Plan

Goal: expose the classifier and parser as MCP tools usable from ChatGPT/Claude.

## Tools
- `list_files`: return available files (mounted training data or user-provided data directory).
- `predict_column(file, column)`: run `predict.py` internally; return class probabilities + top class.
- `parse_file(file)`: run `parser.py`; return path/URI of `output.csv` plus column selection info.

## Flow
1) Client calls `list_files` and chooses a file.
2) Client calls `predict_column` (optional) to inspect columns.
3) Client calls `parse_file`; server runs classifier → pick best phone/company above threshold → parse → write output.

## Implementation (FastAPI server)
- File: `mcp_server.py`
- Run: `uvicorn mcp_server:app --reload --port 8000`
- Endpoints:
  - `GET /files?directory=...` → list CSV/TXT files (defaults to `training-data`).
  - `GET /predict?file=...&column=...&sample=500` → class probabilities and top class.
  - `POST /parse?file=...&threshold=0.4&sample=500` → classify all columns, parse phone/company above threshold, write `<file>_output.csv`, and return paths + scores.
- Internals: reuses the same classifier (heuristics + optional `model.joblib`) and parsers as the CLIs.
- Safety: paths are resolved; only CSV/TXT are listed; parsing writes alongside the input file.
