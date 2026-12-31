"""Run with: python tests/test_recommender.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocessing import load_clean_data  # noqa: E402
from recommender import PropertyRecommender  # noqa: E402

engine = PropertyRecommender(load_clean_data())


def test_filters_are_respected():
    results = engine.recommend(city="Pune", max_budget=8_000_000,
                               configuration="2 BHK")
    assert 0 < len(results) <= 5
    assert (results["city"] == "Pune").all()
    assert (results["price_inr"] <= 8_000_000).all()
    assert (results["configuration"] == "2 BHK").all()


def test_ranked_by_similarity():
    scores = engine.recommend(city="Mumbai", keywords="sea view")["similarity"]
    assert scores.is_monotonic_decreasing


def test_no_match_returns_empty():
    assert engine.recommend(city="Noida").empty


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")