"""
Train a lightweight character n-gram model for column classification.

Usage:
python train_model.py --output model.joblib
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import typer

CLASS_NAMES = ["phone_number", "company_name", "country", "date", "other"]
app = typer.Typer(add_completion=False)
random.seed(42)


def load_training_data(training_dir: Path) -> Dict[str, List[str]]:
    """Load base value pools for each class from provided files."""
    phone = pd.read_csv(training_dir / "phone.csv")["number"].dropna().astype(str).tolist()
    company = pd.read_csv(training_dir / "company.csv")["company"].dropna().astype(str).tolist()
    date = pd.read_csv(training_dir / "dates.csv")["date"].dropna().astype(str).tolist()
    with open(training_dir / "countries.txt", encoding="utf-8") as f:
        country = [line.strip() for line in f if line.strip()]
    other = company[:300] + date[:300] + phone[:300]
    return {
        "phone_number": phone,
        "company_name": company,
        "country": country,
        "date": date,
        "other": other,
    }


def synthesize_columns(
    pool: Dict[str, List[str]],
    columns_per_class: int = 120,
    column_size: int = 80,
    noise_frac: float = 0.1,
) -> Tuple[List[str], List[str]]:
    """
    Build synthetic columns: join sampled cells into a document string.
    """
    docs: List[str] = []
    labels: List[str] = []
    class_names = list(pool.keys())
    for cls, values in pool.items():
        noise_pool = [v for k, vs in pool.items() if k != cls for v in vs]
        for _ in range(columns_per_class):
            col_vals = random.sample(values, k=min(column_size, len(values)))
            # inject noise
            n_noise = max(1, int(noise_frac * len(col_vals)))
            for i in random.sample(range(len(col_vals)), k=n_noise):
                col_vals[i] = random.choice(noise_pool)
            doc = "\n".join(col_vals)
            docs.append(doc)
            labels.append(cls)
    return docs, labels


def train_model(
    training_dir: Path,
    output: Path,
    columns_per_class: int,
    column_size: int,
    noise_frac: float,
):
    pool = load_training_data(training_dir)
    docs, labels = synthesize_columns(pool, columns_per_class, column_size, noise_frac)
    X_train, X_test, y_train, y_test = train_test_split(docs, labels, test_size=0.2, random_state=42, stratify=labels)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50000,
    )
    clf = LogisticRegression(max_iter=300, n_jobs=-1)
    pipeline = Pipeline([("vec", vectorizer), ("clf", clf)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, labels=CLASS_NAMES, output_dict=True)

    payload = {"pipeline": pipeline, "classes": CLASS_NAMES}
    joblib.dump(payload, output)
    return report


@app.command()
def main(
    output: Path = typer.Option(Path("model.joblib"), "--output", "-o", help="Path to save the model"),
    training_dir: Path = typer.Option(Path("training-data"), "--training-dir", "-d", exists=True),
    columns_per_class: int = typer.Option(120, "--columns", "-c", help="Synthetic columns per class"),
    column_size: int = typer.Option(80, "--rows", "-r", help="Rows per synthetic column"),
    noise_frac: float = typer.Option(0.1, "--noise", "-n", help="Noise fraction to inject"),
):
    report = train_model(training_dir, output, columns_per_class, column_size, noise_frac)
    typer.echo(f"Saved model to {output}")
    typer.echo("Validation report:")
    for cls in CLASS_NAMES:
        metrics = report.get(cls, {})
        typer.echo(f"{cls}: precision={metrics.get('precision', 0):.3f} recall={metrics.get('recall', 0):.3f}")


if __name__ == "__main__":
    app()
