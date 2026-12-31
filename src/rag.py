"""Stage 4: retrieval for the RAG assistant (generation is added in stage 5).

question -> extract filters with simple rules -> filter -> TF-IDF ranking
"""
import re

from preprocessing import load_clean_data
from recommender import PropertyRecommender

# Other names people type, mapped to the dataset's city names
CITY_ALIASES = {"delhi": "New Delhi", "bengaluru": "Bangalore",
                "bombay": "Mumbai", "calcutta": "Kolkata", "madras": "Chennai"}

UNITS = {"crore": 10_000_000, "crores": 10_000_000, "cr": 10_000_000,
         "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000,
         "l": 100_000}

BUDGET_WORDS = r"(?:under|below|within|upto|up to|less than|max|maximum|budget(?: of| is)?)"
UNIT_WORDS = r"(crores?|cr|lakhs?|lacs?|l)"


def extract_budget(text: str):
    """'under 80 lakh' -> 8000000. Returns None if no upper limit is found."""
    text = text.lower().replace(",", "")
    # First choice: a number that follows a word such as "under"
    match = re.search(
        rf"\b{BUDGET_WORDS}\s*(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*{UNIT_WORDS}?\b", text)
    if not match:
        # Otherwise "80 lakh budget", but not "above 80 lakh"
        if re.search(r"\b(above|over|more than|minimum|at least)\b", text):
            return None
        match = re.search(rf"(\d+(?:\.\d+)?)\s*{UNIT_WORDS}\b", text)
    if not match:
        return None
    number, unit = float(match.group(1)), match.group(2)
    if unit:
        return round(number * UNITS[unit])
    # A bare number counts only if it is clearly an amount in rupees
    return round(number) if number >= 100_000 else None


def extract_configuration(text: str):
    """'2bhk' or '2 bedroom' -> '2 BHK', the format used in the dataset."""
    match = re.search(r"(\d+(?:\.\d+)?)[\s-]*(bhk|rk|bedrooms?)\b", text.lower())
    if not match:
        return None
    number, unit = match.groups()
    return f"{number} {'RK' if unit == 'rk' else 'BHK'}"


class PropertyRetriever:
    def __init__(self, engine: PropertyRecommender):
        self.engine = engine

    def extract_city(self, text: str):
        text = text.lower()
        names = {city.lower(): city for city in self.engine.cities()}
        names.update(CITY_ALIASES)
        for name, city in names.items():
            if re.search(rf"\b{re.escape(name)}\b", text):
                return city
        return None

    def extract_locality(self, text: str, city=None):
        """Find a known locality written after 'in', 'at', 'near' or 'around'."""
        df = self.engine.df
        if city:
            df = df[df["city"] == city]
        ignore = {c.lower() for c in self.engine.cities()} | set(CITY_ALIASES)
        text = text.lower()
        found = [
            name for name in df["locality"].dropna().unique()
            if name.lower() not in ignore
            and name.lower() in text   # quick check before the regex
            and re.search(rf"\b(in|at|near|around)\s+{re.escape(name.lower())}\b", text)
        ]
        # Prefer the most specific (longest) name
        return max(found, key=len) if found else None

    def retrieve(self, query: str, top_n: int = 5) -> dict:
        """Return the filters used, the matching listings and a status message."""
        city = self.extract_city(query)
        filters = {
            "city": city,
            "locality": self.extract_locality(query, city),
            "max_budget": extract_budget(query),
            "configuration": extract_configuration(query),
        }
        # Without a known place we could return homes from the wrong city
        if not filters["city"] and not filters["locality"]:
            cities = ", ".join(self.engine.cities())
            return {"filters": filters, "listings": self.engine.df.iloc[0:0],
                    "message": f"Please name a location in the dataset. Cities: {cities}."}

        listings = self.engine.recommend(keywords=query, top_n=top_n, **filters)
        message = "" if len(listings) else "No listings match these requirements."
        return {"filters": filters, "listings": listings, "message": message}


if __name__ == "__main__":
    retriever = PropertyRetriever(PropertyRecommender(load_clean_data()))
    for question in ["Find me a 2 BHK property in Pune under 80 lakh",
                     "Find me a 2 BHK property in Noida under 80 lakh"]:
        result = retriever.retrieve(question)
        print(f"\nQuestion: {question}\nFilters: {result['filters']}")
        if result["message"]:
            print(result["message"])
        else:
            print(result["listings"][["Name", "locality", "Price",
                                      "configuration"]].to_string(index=False))