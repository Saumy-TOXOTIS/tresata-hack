"""
CLI to classify columns and parse phone/company columns into structured fields.

Usage:
python parser.py --input path/to/file.csv
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set, Tuple

import sys
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

# Ensure local src is importable
ROOT = Path(__file__).resolve().parent
SRC_PATH = ROOT / "src"
if SRC_PATH.exists():
    sys.path.insert(0, str(SRC_PATH))
else:
    sys.path.insert(0, str(ROOT))

from semantics.predictor import classify_column, load_model  # type: ignore
from semantics.parsers import parse_company, parse_phone  # type: ignore

app = typer.Typer(add_completion=False)
console = Console()


def load_list(path: Path) -> List[str]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [line.strip().lower() for line in f if line.strip()]


def resolve_training_dir() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "training-data",
        here.parent / "training-data",
        here.parent.parent / "training-data",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def resolve_model_path() -> Path:
    here = Path(__file__).resolve().parent
    candidates = [here / "model.joblib", here.parent / "model.joblib", here.parent.parent / "model.joblib"]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def pick_best(column_scores: Dict[str, Dict[str, float]], target: str) -> Tuple[str, float]:
    best_col = ""
    best_score = 0.0
    for col, scores in column_scores.items():
        s = scores.get(target, 0.0)
        if s > best_score:
            best_col = col
            best_score = s
    return best_col, best_score


@app.command()
def main(
    input: Path = typer.Option(..., "--input", "-i", exists=True, help="CSV file path"),
    threshold: float = typer.Option(0.4, "--threshold", "-t", help="Min blended score to parse"),
    sample: int = typer.Option(500, "--sample", "-s", help="Max non-empty rows per column to sample"),
    output: Path = typer.Option(None, "--output", "-o", help="Output CSV path (default: output.csv next to input)"),
):
    training_dir = resolve_training_dir()
    countries = set(load_list(training_dir / "countries.txt"))
    legal = load_list(training_dir / "legal.txt")
    model_path = resolve_model_path()
    model = load_model(model_path)
    if not model:
        console.print("[yellow]Model not found; using heuristics only.[/yellow]")

    df = pd.read_csv(input)
    column_scores: Dict[str, Dict[str, float]] = {}
    for col in df.columns:
        series = df[col].dropna()
        values = series.sample(sample, random_state=42).tolist() if sample and len(series) > sample else series.tolist()
        combined_scores, _ = classify_column(values, countries, legal, model=model)
        column_scores[col] = combined_scores

    phone_col, phone_score = pick_best(column_scores, "phone_number")
    company_col, company_score = pick_best(column_scores, "company_name")

    table = Table(title="Column classification")
    table.add_column("Column")
    table.add_column("Phone", justify="right")
    table.add_column("Company", justify="right")
    table.add_column("Country", justify="right")
    table.add_column("Date", justify="right")
    table.add_column("Other", justify="right")
    for col, sc in column_scores.items():
        table.add_row(
            col,
            f"{sc.get('phone_number', 0):.3f}",
            f"{sc.get('company_name', 0):.3f}",
            f"{sc.get('country', 0):.3f}",
            f"{sc.get('date', 0):.3f}",
            f"{sc.get('other', 0):.3f}",
        )
    console.print(table)
    console.print(f"Selected phone column: {phone_col or 'None'} (score {phone_score:.3f})")
    console.print(f"Selected company column: {company_col or 'None'} (score {company_score:.3f})")

    output_path = output or input.with_name("output.csv")
    result_df = df.copy()

    if phone_col and phone_score >= threshold:
        parsed = result_df[phone_col].fillna("").apply(lambda v: parse_phone(str(v)))
        result_df["Country"] = [p.country for p in parsed]
        result_df["Number"] = [p.number for p in parsed]
    else:
        console.print("[yellow]No phone column above threshold; skipping phone parsing[/yellow]")

    if company_col and company_score >= threshold:
        parsed_c = result_df[company_col].fillna("").apply(lambda v: parse_company(str(v), legal))
        result_df["Name"] = [p.name for p in parsed_c]
        result_df["Legal"] = [p.legal for p in parsed_c]
    else:
        console.print("[yellow]No company column above threshold; skipping company parsing[/yellow]")

    result_df.to_csv(output_path, index=False)
    console.print(f"[green]Wrote parsed output to {output_path}[/green]")


if __name__ == "__main__":
    app()
