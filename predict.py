"""
CLI to classify the semantic type of a column using heuristics + features.

Usage:
python predict.py --input path/to/file.csv --column column_name
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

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

from semantics.features import aggregate_column, summarize  # type: ignore
from semantics.predictor import classify_column, load_model  # type: ignore

app = typer.Typer(add_completion=False)
console = Console()


def load_list(path: Path) -> List[str]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [line.strip().lower() for line in f if line.strip()]


def resolve_training_dir() -> Path:
    """Attempt to locate training-data directory relative to repo root."""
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


@app.command()
def main(
    input: Path = typer.Option(..., "--input", "-i", exists=True, help="CSV file path"),
    column: str = typer.Option(..., "--column", "-c", help="Column name to classify"),
    sample: int = typer.Option(500, "--sample", "-s", help="Max non-empty rows to use"),
    output_format: str = typer.Option(
        "table", "--format", "-f", help="table|json", case_sensitive=False
    ),
):
    training_dir = resolve_training_dir()
    countries = set(load_list(training_dir / "countries.txt"))
    legal = load_list(training_dir / "legal.txt")
    model_path = resolve_model_path()
    model = load_model(model_path)
    if not model:
        console.print("[yellow]Model not found; using heuristics only.[/yellow]")

    df = pd.read_csv(input)
    if column not in df.columns:
        raise typer.BadParameter(f"Column '{column}' not found in {input}")
    series = df[column]
    non_empty = series.dropna()
    if sample and len(non_empty) > sample:
        values = non_empty.sample(sample, random_state=42).tolist()
    else:
        values = non_empty.tolist()

    combined_scores, details = classify_column(values, countries, legal, model=model)
    top, top_score = max(combined_scores.items(), key=lambda kv: kv[1])

    feats = aggregate_column(values, countries=countries, legal_suffixes=legal)

    if output_format.lower() == "json":
        payload = {
            "input": str(input),
            "column": column,
            "top_class": top,
            "top_score": top_score,
            "scores": combined_scores,
            "details": details,
            "features": summarize(feats),
        }
        console.print_json(data=payload)
    else:
        table = Table(title=f"Prediction for {column} in {input.name}")
        table.add_column("Class")
        table.add_column("Score", justify="right")
        for cls, val in sorted(combined_scores.items(), key=lambda kv: kv[1], reverse=True):
            table.add_row(cls, f"{val:.3f}")
        console.print(table)
        console.print(f"Top class: [bold]{top}[/] ({top_score:.3f})")


if __name__ == "__main__":
    app()
