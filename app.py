import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# The project's modules live in src/
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from preprocessing import load_clean_data  # noqa: E402
from rag import PropertyRetriever, ask  # noqa: E402
from recommender import PropertyRecommender  # noqa: E402


@st.cache_resource  # load the CSV and fit TF-IDF once, not on every click
def load_engine() -> PropertyRecommender:
    return PropertyRecommender(load_clean_data())


def show_listings(listings: pd.DataFrame) -> None:
    """One card per property. Unknown values are left out."""
    for number, (_, row) in enumerate(listings.iterrows(), start=1):
        with st.container(border=True):
            st.markdown(f"**[{number}] {row['Property Title']}**")
            details = [("Project", row["Name"]), ("Location", row["Location"]),
                       ("Price", row["Price"]), ("Configuration", row["configuration"]),
                       ("Area (sq ft)", row["area_sqft"]),
                       ("Similarity", f"{row['similarity']:.2f}")]
            st.write(" · ".join(f"{label}: {value}" for label, value in details
                                if pd.notna(value)))
            with st.expander("Description"):
                st.write(row["Description"])


def recommendation_tab(engine: PropertyRecommender) -> None:
    city = st.selectbox("City", engine.cities())
    locality = st.selectbox("Locality (optional)",
                            ["Any"] + engine.localities(city))
    budget_lakh = st.number_input("Maximum budget (₹ lakh, 0 = no limit)",
                                  min_value=0.0, value=80.0, step=5.0)
    configuration = st.selectbox("BHK", ["Any"] + engine.configurations())
    keywords = st.text_input("Preferences (optional)",
                             placeholder="gym, swimming pool, near metro")

    if st.button("Recommend properties"):
        # session_state keeps results on screen when the page reruns
        st.session_state["recommendations"] = engine.recommend(
            city=city,
            locality=None if locality == "Any" else locality,
            max_budget=budget_lakh * 100_000 or None,
            configuration=None if configuration == "Any" else configuration,
            keywords=keywords,
        )

    results = st.session_state.get("recommendations")
    if results is None:
        return
    if results.empty:
        st.info("No listings match. Try a higher budget or fewer filters.")
    else:
        st.caption("Similarity measures how closely the listing's text matches "
                   "your search. It is not a quality rating.")
        show_listings(results)


def assistant_tab(engine: PropertyRecommender) -> None:
    query = st.text_input("Ask about properties",
                          placeholder="Find me a 2 BHK in Pune under 80 lakh")

    if st.button("Ask") and query.strip():
        with st.spinner("Searching listings and writing an answer..."):
            st.session_state["assistant"] = ask(PropertyRetriever(engine), query)

    result = st.session_state.get("assistant")
    if result is None:
        return
    st.markdown(result["answer"])
    if not result["listings"].empty:
        used = ", ".join(f"{key}: {value}" for key, value
                         in result["filters"].items() if value)
        st.caption(f"Filters understood: {used}")
        st.subheader("Retrieved listings used as context")
        show_listings(result["listings"])
        st.caption("AI answers can be wrong. Check them against these listings.")


st.set_page_config(page_title="Property Finder", page_icon="🏠")
st.title("Property Discovery & Recommendation")

engine = load_engine()
recommend_section, assistant_section = st.tabs(
    ["Property Recommendations", "AI Property Assistant"])
with recommend_section:
    recommendation_tab(engine)
with assistant_section:
    assistant_tab(engine)