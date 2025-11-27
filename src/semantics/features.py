"""
Feature extraction utilities for semantic column classification.
The goal is to produce robust, interpretable statistics over column values.
"""
from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Set

try:
    import phonenumbers  # type: ignore
except ImportError:  # pragma: no cover - optional dependency during early dev
    phonenumbers = None

# Precompiled regexes
RE_LETTER = re.compile(r"[A-Za-z]")
RE_DIGIT = re.compile(r"\d")
RE_PHONE_E164 = re.compile(r"^\+\d{6,15}$")
RE_PHONE_GENERIC = re.compile(r"^\+?\d[\d\s().-]{5,}$")
RE_PHONE_NANP = re.compile(r"^\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}$")
RE_DATE_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RE_DATE_SLASH = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}$")
RE_DATE_DOTTED = re.compile(r"^\d{1,2}\.\d{1,2}\.\d{2,4}$")
RE_DATE_TEXTUAL = re.compile(
    r"\b("
    r"jan|january|feb|february|mar|march|apr|april|may|jun|june|jul|july|aug|august|"
    r"sep|sept|september|oct|october|nov|november|dec|december"
    r")\b",
    re.IGNORECASE,
)
RE_DATE_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}t\d{2}:\d{2}", re.IGNORECASE)
RE_ORDINAL_DAY = re.compile(r"\b\d{1,2}(st|nd|rd|th)\b", re.IGNORECASE)

PUNCTUATION = {"+", "-", "/", ".", ",", "(", ")", " "}


def _clean(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def char_stats(value: str) -> dict:
    """Compute per-value character distribution stats."""
    if not value:
        return {
            "len": 0,
            "letters": 0,
            "digits": 0,
            "spaces": 0,
            "punct": 0,
            "other": 0,
            "entropy": 0.0,
        }
    length = len(value)
    letters = sum(ch.isalpha() for ch in value)
    digits = sum(ch.isdigit() for ch in value)
    spaces = sum(ch.isspace() for ch in value)
    punct = sum(ch in PUNCTUATION for ch in value)
    other = length - letters - digits - spaces
    counts = Counter(value)
    probs = [c / length for c in counts.values()]
    entropy = -sum(p * math.log(p + 1e-12, 2) for p in probs)
    return {
        "len": length,
        "letters": letters,
        "digits": digits,
        "spaces": spaces,
        "punct": punct,
        "other": other,
        "entropy": entropy,
    }


def regex_hits(value: str) -> dict:
    """Return a dictionary of regex matches for phone/date patterns."""
    return {
        "phone_e164": bool(RE_PHONE_E164.search(value)),
        "phone_nanp": bool(RE_PHONE_NANP.search(value)),
        "phone_generic": bool(RE_PHONE_GENERIC.search(value)),
        "date_iso": bool(RE_DATE_ISO.search(value)),
        "date_slash": bool(RE_DATE_SLASH.search(value)),
        "date_dotted": bool(RE_DATE_DOTTED.search(value)),
        "date_textual": bool(RE_DATE_TEXTUAL.search(value)),
        "date_timestamp": bool(RE_DATE_TIMESTAMP.search(value)),
        "date_ordinal": bool(RE_ORDINAL_DAY.search(value)),
    }


def in_country_list(value: str, countries: Set[str]) -> bool:
    cleaned = re.sub(r"[^\w\s]", " ", value.lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return bool(cleaned) and cleaned in countries


def has_legal_suffix(value: str, legal_suffixes: Sequence[str]) -> bool:
    lowered = value.lower()
    for suffix in legal_suffixes:
        if lowered.endswith(" " + suffix) or lowered == suffix:
            return True
    return False


@dataclass
class ColumnFeatures:
    non_empty: int
    empty: int
    total: int
    len_mean: float
    len_median: float
    len_p90: float
    entropy_mean: float
    digit_share: float
    letter_share: float
    space_share: float
    punct_share: float
    phone_regex_share: float
    date_regex_share: float
    country_match_share: float
    legal_suffix_share: float
    starts_with_plus_share: float
    starts_with_digit_share: float
    unique_ratio: float
    phonenumbers_parse_share: float


def aggregate_column(
    values: Iterable,
    countries: Set[str],
    legal_suffixes: Sequence[str],
    parse_phone: bool = True,
) -> ColumnFeatures:
    """
    Compute aggregate stats for a column of values.
    """
    cleaned: List[str] = [_clean(v) for v in values]
    total = len(cleaned)
    non_empty_values = [v for v in cleaned if v]
    empty = total - len(non_empty_values)
    parsed_success = 0
    stats = []
    phone_hits = 0
    date_hits = 0
    country_hits = 0
    legal_hits = 0
    starts_plus = 0
    starts_digit = 0
    for v in non_empty_values:
        cs = char_stats(v)
        stats.append(cs)
        rh = regex_hits(v)
        phone_hit = rh["phone_e164"] or rh["phone_nanp"] or rh["phone_generic"]
        date_hit = (
            rh["date_iso"]
            or rh["date_slash"]
            or rh["date_dotted"]
            or rh["date_textual"]
            or rh["date_timestamp"]
            or rh["date_ordinal"]
        )
        phone_hits += int(phone_hit)
        date_hits += int(date_hit)
        country_hits += int(in_country_list(v, countries))
        legal_hits += int(has_legal_suffix(v, legal_suffixes))
        if v.startswith("+"):
            starts_plus += 1
        if v[:1].isdigit():
            starts_digit += 1
        if parse_phone and phonenumbers:
            try:
                parsed = phonenumbers.parse(v, None)
                if phonenumbers.is_possible_number(parsed):
                    parsed_success += 1
            except Exception:
                pass

    def safe_mean(seq, default=0.0):
        return sum(seq) / len(seq) if seq else default

    def safe_median(seq, default=0.0):
        try:
            return statistics.median(seq) if seq else default
        except statistics.StatisticsError:
            return default

    lengths = [s["len"] for s in stats]
    entropies = [s["entropy"] for s in stats]
    digit_ratio = [s["digits"] / s["len"] for s in stats if s["len"] > 0]
    letter_ratio = [s["letters"] / s["len"] for s in stats if s["len"] > 0]
    space_ratio = [s["spaces"] / s["len"] for s in stats if s["len"] > 0]
    punct_ratio = [s["punct"] / s["len"] for s in stats if s["len"] > 0]
    unique_ratio = len(set(non_empty_values)) / len(non_empty_values) if non_empty_values else 0.0

    len_p90 = statistics.quantiles(lengths, n=10)[-1] if lengths else 0.0

    return ColumnFeatures(
        non_empty=len(non_empty_values),
        empty=empty,
        total=total,
        len_mean=safe_mean(lengths),
        len_median=safe_median(lengths),
        len_p90=len_p90,
        entropy_mean=safe_mean(entropies),
        digit_share=safe_mean(digit_ratio),
        letter_share=safe_mean(letter_ratio),
        space_share=safe_mean(space_ratio),
        punct_share=safe_mean(punct_ratio),
        phone_regex_share=phone_hits / len(non_empty_values) if non_empty_values else 0.0,
        date_regex_share=date_hits / len(non_empty_values) if non_empty_values else 0.0,
        country_match_share=country_hits / len(non_empty_values) if non_empty_values else 0.0,
        legal_suffix_share=legal_hits / len(non_empty_values) if non_empty_values else 0.0,
        starts_with_plus_share=starts_plus / len(non_empty_values) if non_empty_values else 0.0,
        starts_with_digit_share=starts_digit / len(non_empty_values) if non_empty_values else 0.0,
        unique_ratio=unique_ratio,
        phonenumbers_parse_share=parsed_success / len(non_empty_values) if non_empty_values else 0.0,
    )


def summarize(features: ColumnFeatures) -> dict:
    """Convert dataclass to a plain dict for logging/JSON."""
    return features.__dict__.copy()
