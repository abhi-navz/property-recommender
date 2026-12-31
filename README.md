# Property Discovery & Recommendation System

A Python app that recommends properties from Indian city listings and answers
natural-language questions about them.

- **Recommendations:** hard filters (city, locality, budget, BHK), then ranking
  with TF-IDF and cosine similarity.
- **AI assistant:** a simple RAG pipeline. It retrieves listings from the same
  data and asks a Groq-hosted LLM to answer from them.

**Stack:** Python, Pandas, Scikit-learn, Groq API, Streamlit.

## How it works

    Recommendations: preferences -> filters -> TF-IDF + cosine similarity -> top 5
    AI assistant:    question -> rule-based filters -> same ranking -> top 5
                     -> Groq LLM -> answer + the listings used

## Project structure

    app.py                  Streamlit interface
    src/inspect_data.py     Reports the dataset's columns
    src/preprocessing.py    Loading and cleaning
    src/recommender.py      Filtering and ranking
    src/rag.py              Retrieval and answer generation
    tests/                  Tests
    data/properties.csv     Dataset (not committed)

## Setup

    git clone https://github.com/YOUR_USERNAME/property-recommender.git
    cd property-recommender
    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt

1. Download the dataset from
   https://www.kaggle.com/datasets/rakkesharv/real-estate-data-from-7-indian-cities
   and save the CSV as `data/properties.csv`.
2. Copy `.env.example` to `.env` and set `GROQ_API_KEY`
   (from https://console.groq.com/keys).

## Run

    streamlit run app.py

## Test

The tests need the dataset but no API key.

    python tests/test_preprocessing.py
    python tests/test_recommender.py
    python tests/test_rag.py
    python tests/test_app.py

## Data handling

- Original columns are kept; cleaned values go into new columns.
- Prices such as "₹1.99 Cr" and "₹48.0 L" are converted to rupees.
- Sale prices below ₹1 lakh are treated as unknown.
- City and locality come from `Location`; BHK and property type from the title.
- Fully duplicated rows are removed. Missing values are never filled in.

## Limitations

- The data is a static snapshot: listings, prices and availability may be outdated.
- Noida is not a city in this dataset.
- Questions are parsed with simple rules. Minimum budgets, price ranges,
  "not in ..." and follow-up questions are not supported.
- TF-IDF matches words, not meaning, so synonyms can be missed.
- The similarity score measures text match, not property quality.
- RAG reduces hallucinations but does not eliminate them. Verify answers
  against the listings shown.