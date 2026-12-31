"""Run with: python tests/test_rag.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocessing import load_clean_data  # noqa: E402
from rag import PropertyRetriever, extract_budget, extract_configuration  # noqa: E402
from recommender import PropertyRecommender  # noqa: E402

retriever = PropertyRetriever(PropertyRecommender(load_clean_data()))


def test_budget():
    assert extract_budget("under 80 lakh") == 8_000_000
    assert extract_budget("within ₹1.5 Cr") == 15_000_000
    assert extract_budget("a 2 BHK in Pune") is None
    assert extract_budget("above 80 lakh") is None


def test_configuration():
    assert extract_configuration("2bhk flat") == "2 BHK"
    assert extract_configuration("1 RK") == "1 RK"


def test_retrieval_respects_filters():
    result = retriever.retrieve("2 BHK in Bengaluru under 80 lakh")
    listings = result["listings"]
    assert result["filters"]["city"] == "Bangalore"
    assert 0 < len(listings) <= 5
    assert (listings["price_inr"] <= 8_000_000).all()
    assert (listings["configuration"] == "2 BHK").all()


def test_locality():
    result = retriever.retrieve("2 BHK in Hinjewadi, Pune")
    assert "hinjewadi" in result["filters"]["locality"].lower()


def test_unknown_city_returns_nothing():
    result = retriever.retrieve("2 BHK in Noida under 80 lakh")
    assert result["listings"].empty and result["message"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")