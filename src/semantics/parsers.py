"""
Parsing helpers for phone numbers and company names.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

try:
    import phonenumbers  # type: ignore
except ImportError:  # pragma: no cover
    phonenumbers = None


@dataclass
class PhoneParseResult:
    raw: str
    country: str
    number: str
    method: str  # e.g., "phonenumbers", "regex", "unknown"


def parse_phone(value: str) -> PhoneParseResult:
    cleaned = value.strip()
    if phonenumbers:
        try:
            parsed = phonenumbers.parse(cleaned, None)
            if phonenumbers.is_possible_number(parsed):
                country = phonenumbers.region_code_for_number(parsed) or "Unknown"
                number = str(parsed.national_number)
                return PhoneParseResult(raw=value, country=country, number=number, method="phonenumbers")
        except Exception:
            pass

    # Fallback: simple regex clean
    digits = re.sub(r"[^\d+]", "", cleaned)
    country = "Unknown"
    number = digits
    if digits.startswith("+"):
        country = "Unknown"  # Placeholder: can map prefix to country code if needed
        number = digits.lstrip("+")
    return PhoneParseResult(raw=value, country=country, number=number, method="regex")


@dataclass
class CompanyParseResult:
    raw: str
    name: str
    legal: str
    method: str


def parse_company(value: str, legal_suffixes: Sequence[str]) -> CompanyParseResult:
    original = value
    lowered = value.lower().strip()
    # Find the longest matching suffix
    matched_suffix = ""
    for suffix in sorted(legal_suffixes, key=len, reverse=True):
        if lowered.endswith(" " + suffix) or lowered == suffix:
            matched_suffix = suffix
            break
    if matched_suffix:
        name_part = lowered[: -len(matched_suffix)].rstrip(", .")
    else:
        name_part = lowered
    name_clean = re.sub(r"\s+", " ", name_part).strip()
    legal_clean = matched_suffix.strip()
    # Presentable casing (keep simple to avoid locale surprises)
    presentable_name = " ".join(w.capitalize() for w in name_clean.split())
    return CompanyParseResult(raw=original, name=presentable_name, legal=legal_clean, method="suffix")
