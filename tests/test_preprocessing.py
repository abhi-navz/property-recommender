"""Run with: python tests/test_preprocessing.py"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocessing import (clean_text, load_clean_data, parse_price,  # noqa: E402
                           split_location)


def test_parse_price():
    assert round(parse_price("₹1.99 Cr")) == 19_900_000
    assert parse_price("₹48.0 L") == 4_800_000
    assert round(parse_price("₹95.45 Lacs")) == 9_545_000
    assert math.isnan(parse_price("₹1.0"))      # placeholder price
    assert math.isnan(parse_price("₹55.0k"))    # too low for a sale
    assert math.isnan(parse_price("on request"))


def test_clean_text():
    assert clean_text("2 BHK Flat, Pune!") == "2bhk flat pune"
    assert clean_text("2.5 BHK") == "2_5bhk"


def test_split_location():
    assert split_location("A, West Tambaram,Chennai") == ("West Tambaram", "Chennai")


def test_real_data():
    df = load_clean_data()
    assert len(df) > 0
    assert df["city"].notna().all()
    assert df["price_inr"].dropna().min() >= 100_000


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")