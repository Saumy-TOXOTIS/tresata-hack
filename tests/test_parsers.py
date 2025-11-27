import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from semantics.parsers import parse_phone, parse_company  # type: ignore


def test_parse_phone_e164():
    res = parse_phone("+1 415-555-2671")
    assert res.number.endswith("5552671")
    assert res.country in {"US", "Unknown"}
    assert res.method in {"phonenumbers", "regex"}


def test_parse_phone_fallback():
    res = parse_phone("123-456-7890")
    assert res.number.replace(" ", "").replace("-", "") != ""
    assert res.method in {"phonenumbers", "regex"}


def test_parse_company_suffix_detection():
    legal = ["pvt ltd", "inc", "gmbh"]
    res = parse_company("Tresata pvt ltd", legal)
    assert res.legal == "pvt ltd"
    assert "tresata" in res.name.lower()


def test_parse_company_no_suffix():
    res = parse_company("First National Bank", legal_suffixes=[])
    assert res.legal == ""
    assert res.name.lower() == "first national bank"
