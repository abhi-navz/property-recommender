"""Stage 3: content-based recommendations (filter first, then rank by text)."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import clean_text, load_clean_data


class PropertyRecommender:
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        # TF-IDF gives a high weight to words that are frequent in one listing
        # but rare across all listings. Fit once, then reuse for every search.
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.df["search_text"])

    # ---- Values for the dropdowns ----
    def cities(self) -> list:
        return sorted(self.df["city"].dropna().unique())

    def localities(self, city: str) -> list:
        rows = self.df[self.df["city"] == city]
        return sorted(rows["locality"].dropna().unique())

    def configurations(self) -> list:
        """['1 BHK', '1 RK', '1.5 BHK', '2 BHK', ...] in numeric order."""
        values = self.df["configuration"].dropna().unique()
        return sorted(values, key=lambda v: (float(v.split()[0]), v))

    # ---- Search ----
    def filter(self, city=None, locality=None, max_budget=None,
               configuration=None) -> pd.DataFrame:
        """Hard rules: a property either satisfies them or is removed."""
        mask = pd.Series(True, index=self.df.index)
        if city:
            mask &= self.df["city"].str.lower() == city.lower()
        if locality:
            mask &= self.df["locality"].str.lower() == locality.lower()
        if max_budget:
            # A missing price compares as False, so it is excluded
            mask &= self.df["price_inr"] <= max_budget
        if configuration:
            mask &= self.df["configuration"] == configuration
        return self.df[mask]

    def similarity(self, text: str, indices) -> list:
        """Cosine similarity between the query and the chosen rows (0 to 1)."""
        query_vector = self.vectorizer.transform([clean_text(text)])
        return cosine_similarity(query_vector, self.matrix[indices]).ravel()

    def recommend(self, city=None, locality=None, max_budget=None,
                  configuration=None, keywords="", top_n=5) -> pd.DataFrame:
        """Return up to top_n matches, most similar first. Budget is in rupees."""
        matches = self.filter(city, locality, max_budget, configuration).copy()
        if matches.empty:
            return matches.assign(similarity=pd.Series(dtype=float))

        parts = [keywords, configuration, locality, city]
        query = " ".join(p for p in parts if p)
        matches["similarity"] = self.similarity(query, matches.index)

        # Ties are broken by the lower price
        matches = matches.sort_values(["similarity", "price_inr"],
                                      ascending=[False, True])
        # Hide listings that would look identical on screen
        matches = matches.drop_duplicates(
            ["Property Title", "Location", "price_inr", "area_sqft"])
        return matches.head(top_n)


if __name__ == "__main__":
    recommender = PropertyRecommender(load_clean_data())
    results = recommender.recommend(
        city="Pune", max_budget=8_000_000, configuration="2 BHK",
        keywords="gym swimming pool")
    print(results[["Name", "locality", "Price", "area_sqft",
                   "similarity"]].to_string(index=False))