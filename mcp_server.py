"""
Minimal FastAPI MCP-like server that exposes list_files, predict_column, and parse_file tools.

Run:
uvicorn mcp_server:app --reload --port 8000
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

ROOT = Path(__file__).resolve().parent
SRC_PATH = ROOT / "src"
sys.path.insert(0, str(SRC_PATH))

from semantics.predictor import classify_column, load_model  # type: ignore
from semantics.parsers import parse_company, parse_phone  # type: ignore

app = FastAPI(title="MCP Connector", version="0.1.0")


def load_list(path: Path) -> List[str]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [line.strip().lower() for line in f if line.strip()]


def resolve_training_dir() -> Path:
    candidates = [ROOT / "training-data", ROOT.parent / "training-data"]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def resolve_model_path() -> Path | None:
    for c in [ROOT / "model.joblib", ROOT.parent / "model.joblib"]:
        if c.exists():
            return c
    return None


@app.get("/files")
def list_files(directory: str | None = None) -> Dict[str, Any]:
    """
    List available files (CSV/TXT) in the training-data directory or a provided directory.
    """
    base = Path(directory) if directory else resolve_training_dir()
    if not base.exists():
        raise HTTPException(status_code=404, detail="Directory not found")
    files = []
    for path in base.iterdir():
        if path.suffix.lower() in {".csv", ".txt"} and path.is_file():
            files.append({"name": path.name, "path": str(path.resolve())})
    return {"directory": str(base.resolve()), "files": files}


@app.get("/predict")
def predict_column(
    file: str = Query(..., description="Path to CSV file"),
    column: str = Query(..., description="Column name"),
    sample: int = Query(500, description="Max non-empty rows to sample"),
) -> Dict[str, Any]:
    path = Path(file)
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    df = pd.read_csv(path)
    if column not in df.columns:
        raise HTTPException(status_code=400, detail="Column not found")

    training_dir = resolve_training_dir()
    countries = set(load_list(training_dir / "countries.txt"))
    legal = load_list(training_dir / "legal.txt")
    model = load_model(resolve_model_path())

    series = df[column].dropna()
    values = series.sample(sample, random_state=42).tolist() if sample and len(series) > sample else series.tolist()
    combined_scores, details = classify_column(values, countries, legal, model=model)
    top_class, top_score = max(combined_scores.items(), key=lambda kv: kv[1])
    return {
        "file": str(path.resolve()),
        "column": column,
        "top_class": top_class,
        "top_score": top_score,
        "scores": combined_scores,
        "details": details,
    }


@app.post("/parse")
def parse_file(
    file: str = Query(..., description="Path to CSV file"),
    threshold: float = Query(0.4, description="Min score to trigger parsing"),
    sample: int = Query(500, description="Max non-empty rows to sample per column"),
) -> Dict[str, Any]:
    path = Path(file)
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    df = pd.read_csv(path)

    training_dir = resolve_training_dir()
    countries = set(load_list(training_dir / "countries.txt"))
    legal = load_list(training_dir / "legal.txt")
    model = load_model(resolve_model_path())

    column_scores: Dict[str, Dict[str, float]] = {}
    for col in df.columns:
        series = df[col].dropna()
        values = series.sample(sample, random_state=42).tolist() if sample and len(series) > sample else series.tolist()
        combined_scores, _ = classify_column(values, countries, legal, model=model)
        column_scores[col] = combined_scores

    # Pick best phone and company
    phone_col = max(column_scores.items(), key=lambda kv: kv[1].get("phone_number", 0.0))[0] if column_scores else ""
    company_col = max(column_scores.items(), key=lambda kv: kv[1].get("company_name", 0.0))[0] if column_scores else ""
    phone_score = column_scores.get(phone_col, {}).get("phone_number", 0.0)
    company_score = column_scores.get(company_col, {}).get("company_name", 0.0)

    result_df = df.copy()
    parsed_info = {}

    if phone_col and phone_score >= threshold:
        parsed = result_df[phone_col].fillna("").apply(lambda v: parse_phone(str(v)))
        result_df["Country"] = [p.country for p in parsed]
        result_df["Number"] = [p.number for p in parsed]
        parsed_info["phone"] = {"column": phone_col, "score": phone_score}

    if company_col and company_score >= threshold:
        parsed_c = result_df[company_col].fillna("").apply(lambda v: parse_company(str(v), legal))
        result_df["Name"] = [p.name for p in parsed_c]
        result_df["Legal"] = [p.legal for p in parsed_c]
        parsed_info["company"] = {"column": company_col, "score": company_score}

    output_path = path.with_name(f"{path.stem}_output.csv")
    result_df.to_csv(output_path, index=False)

    return {
        "file": str(path.resolve()),
        "output": str(output_path.resolve()),
        "column_scores": column_scores,
        "parsed": parsed_info,
    }
