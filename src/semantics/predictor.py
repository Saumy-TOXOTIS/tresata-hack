"""
Shared predictor utilities: blend heuristics with optional ML model.
"""
from __future__ import annotations

import joblib
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .features import aggregate_column
from .heuristics import score as heuristic_score

CLASS_NAMES = ["phone_number", "company_name", "country", "date", "other"]


class ModelBundle:
    def __init__(self, pipeline, classes: Sequence[str]):
        self.pipeline = pipeline
        self.classes = list(classes)


def load_model(model_path: Path | None) -> ModelBundle | None:
    if not model_path:
        return None
    if not model_path.exists():
        return None
    data = joblib.load(model_path)
    pipeline = data.get("pipeline")
    classes = data.get("classes", [])
    if pipeline is None or not classes:
        return None
    return ModelBundle(pipeline=pipeline, classes=classes)


def normalize(scores: Dict[str, float]) -> Dict[str, float]:
    total = sum(scores.values())
    if total <= 0:
        # fallback to uniform
        uniform = 1.0 / len(CLASS_NAMES)
        return {c: uniform for c in CLASS_NAMES}
    return {k: v / total for k, v in scores.items()}


def blend_scores(
    heuristic_probs: Dict[str, float],
    model_probs: Dict[str, float] | None,
    weight_model: float = 0.7,
) -> Dict[str, float]:
    if not model_probs:
        return heuristic_probs
    blended: Dict[str, float] = {}
    for cls in CLASS_NAMES:
        blended[cls] = weight_model * model_probs.get(cls, 0.0) + (1 - weight_model) * heuristic_probs.get(
            cls, 0.0
        )
    return normalize(blended)


def classify_column(
    values: Iterable,
    countries: Set[str],
    legal_suffixes: Sequence[str],
    model: ModelBundle | None = None,
    sample_doc: str | None = None,
    weight_model: float = 0.3,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """
    Compute blended probabilities for a column. Returns (combined_probs, details)
    details contains 'heuristics' and optionally 'model'.
    """
    feats = aggregate_column(values, countries=countries, legal_suffixes=legal_suffixes)
    heur_scores = heuristic_score(feats)
    heur_probs = normalize(heur_scores)

    model_probs = None
    if model:
        # Convert values to a document string
        doc = sample_doc if sample_doc is not None else "\n".join(str(v) for v in values)
        try:
            proba = model.pipeline.predict_proba([doc])[0]
            model_probs = {cls: prob for cls, prob in zip(model.classes, proba)}
            # Ensure all classes present
            for cls in CLASS_NAMES:
                model_probs.setdefault(cls, 0.0)
        except Exception:
            model_probs = None

    combined = blend_scores(heur_probs, model_probs, weight_model=weight_model)
    details = {"heuristics": heur_probs}
    if model_probs:
        details["model"] = model_probs
    return combined, details
