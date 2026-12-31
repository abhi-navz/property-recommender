# Property Discovery & Recommendation System

Content-based property recommendations (TF-IDF + cosine similarity) and a simple
RAG assistant (Groq), built with Python and Streamlit. Work in progress.

## Setup

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt

## Dataset

Download from
https://www.kaggle.com/datasets/rakkesharv/real-estate-data-from-7-indian-cities
and save the CSV as `data/properties.csv`.

## Inspect the data

    python src/inspect_data.py
