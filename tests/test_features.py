import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from semantics.features import aggregate_column  # type: ignore


def test_aggregate_phone_signals():
    values = ["+1 415-555-1234", "(212) 555-9876", "+44 20 7946 0000"]
    feats = aggregate_column(values, countries=set(), legal_suffixes=[])
    assert feats.phone_regex_share > 0.6
    assert feats.starts_with_plus_share > 0.3


def test_aggregate_company_signals():
    legal = ["inc", "ltd", "gmbh"]
    values = ["Acme Inc", "Beta Ltd", "Gamma GmbH"]
    feats = aggregate_column(values, countries=set(), legal_suffixes=legal)
    assert feats.legal_suffix_share > 0.6
    assert feats.letter_share > 0.5


def test_aggregate_country_signals():
    countries = {"india", "germany", "france"}
    values = ["India", "Germany", "France"]
    feats = aggregate_column(values, countries=countries, legal_suffixes=[])
    assert feats.country_match_share == 1.0
