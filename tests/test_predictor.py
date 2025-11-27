import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from semantics.predictor import blend_scores, normalize  # type: ignore


def test_normalize_distribution():
    scores = {"a": 1.0, "b": 1.0}
    probs = normalize(scores)
    assert abs(sum(probs.values()) - 1.0) < 1e-6


def test_blend_prefers_model_when_available():
    heur = {"phone_number": 0.2, "other": 0.8}
    model = {"phone_number": 0.9, "other": 0.1}
    blended = blend_scores(heur, model, weight_model=0.7)
    assert blended["phone_number"] > heur["phone_number"]
