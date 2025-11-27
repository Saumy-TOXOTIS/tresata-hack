"""
Heuristic classification layer built on top of aggregated column features.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from .features import ColumnFeatures


@dataclass
class Thresholds:
    country: float = 0.5
    company: float = 0.35
    date: float = 0.5
    phone: float = 0.4
    phone_regex: float = 0.6


def score(features: ColumnFeatures, thresholds: Thresholds | None = None) -> Dict[str, float]:
    """
    Produce heuristic scores per class in [0,1].
    """
    t = thresholds or Thresholds()
    scores = {
        "country": features.country_match_share,
        "company_name": features.legal_suffix_share,
        "date": features.date_regex_share,
        "phone_number": max(features.phonenumbers_parse_share, features.phone_regex_share),
        "other": 0.01,  # small floor to keep non-zero mass
    }

    # Boosts
    if features.starts_with_plus_share > 0.1:
        scores["phone_number"] += 0.1
    if features.starts_with_digit_share < 0.2 and features.letter_share > 0.6:
        scores["company_name"] += 0.05
    if features.digit_share < 0.05 and features.letter_share > 0.6:
        scores["country"] += 0.05

    # Cap to [0,1]
    for k, v in scores.items():
        scores[k] = max(0.0, min(1.0, v))
    return scores


def top_class(scores: Dict[str, float]) -> Tuple[str, float]:
    """
    Return (class, score) for the max-scoring class.
    """
    return max(scores.items(), key=lambda kv: kv[1])
