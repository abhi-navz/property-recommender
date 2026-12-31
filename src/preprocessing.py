"""Stage 2: load the CSV, clean it and add structured columns.

Original columns are never changed; cleaned values go into new columns.
Values that are missing or clearly wrong stay missing (never invented).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "properties.csv"

REQUIRED_COLUMNS = [
    "Name", "Property Title", "Price", "Location", "Total_Area",
    "Price_per_SQFT", "Description", "Baths", "Balcony",
]

# Rupees per unit: "L"/"Lacs" = lakh, "Cr" = crore, "k" = thousand
PRICE_UNITS = {"": 1, "k": 1_000, "l": 100_000, "lacs": 100_000, "cr": 10_000_000}

# The dataset has sale prices like "₹1.0" that cannot be real
MIN_VALID_PRICE = 100_000


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and check that the expected columns exist."""
    df = pd.read_csv(path, encoding="utf-8")
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    return df


def parse_price(value) -> float:
    """Convert text such as '₹1.99 Cr' or '₹48.0 L' to rupees."""
    if pd.isna(value):
        return np.nan
    text = str(value).replace("₹", "").replace(",", "").strip().lower()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(k|l|lacs|cr)?", text)
    if not match:
        return np.nan
    number, unit = match.groups()
    rupees = float(number) * PRICE_UNITS[unit or ""]
    return rupees if rupees >= MIN_VALID_PRICE else np.nan


def clean_text(text) -> str:
    """Lowercase, remove punctuation and join BHK counts into one token.

    TF-IDF ignores single characters, so the "2" in "2 BHK" would be lost.
    Writing it as "2bhk" keeps it. "2.5 BHK" becomes "2_5bhk".
    """
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"(\d)\.(\d)", r"\1_\2", text)   # protect decimal points
    text = re.sub(r"[^\w\s]", " ", text)           # drop punctuation
    text = re.sub(r"\b(\d+(?:_\d+)?)\s*(bhk|rk)\b", r"\1\2", text)
    return " ".join(text.split())                  # collapse extra spaces


def split_location(location) -> tuple:
    """'Kasthuribai Nagar, West Tambaram,Chennai' -> ('West Tambaram', 'Chennai')."""
    if pd.isna(location):
        return (np.nan, np.nan)
    parts = [p.strip() for p in str(location).split(",") if p.strip()]
    if not parts:
        return (np.nan, np.nan)
    locality = parts[-2] if len(parts) > 1 else np.nan
    return (locality, parts[-1])


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy with extra structured and search columns."""
    df = df.drop_duplicates().reset_index(drop=True)

    df["price_inr"] = df["Price"].map(parse_price)

    places = df["Location"].map(split_location)
    df["locality"] = places.str[0]
    df["city"] = places.str[1]

    # Titles look like "3 BHK Flat for sale in ..." or "1 RK Flat for sale in ..."
    title = df["Property Title"].str.extract(
        r"^\s*(?P<count>\d+(?:\.\d+)?)\s*(?P<unit>BHK|RK)\s+(?P<type>.*?)\s+for sale",
        flags=re.IGNORECASE,
    )
    df["configuration"] = title["count"] + " " + title["unit"].str.upper()
    # A "1 RK" is not a 1 BHK, so it gets no BHK number
    is_bhk = title["unit"].str.upper() == "BHK"
    df["bhk"] = pd.to_numeric(title["count"].where(is_bhk))
    df["property_type"] = title["type"]

    # Zero or negative numbers mean "unknown"
    df["area_sqft"] = df["Total_Area"].where(df["Total_Area"] > 0)
    df["price_per_sqft"] = df["Price_per_SQFT"].where(df["Price_per_SQFT"] > 0)

    # One text field per property: this is what TF-IDF will read
    balcony = np.where(df["Balcony"] == "Yes", "balcony", "")
    combined = (
        df["Property Title"].fillna("") + " " + df["Name"].fillna("") + " "
        + df["Location"].fillna("") + " " + df["Description"].fillna("") + " "
        + balcony
    )
    df["search_text"] = combined.map(clean_text)
    return df


def load_clean_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """The one function the rest of the project needs."""
    return preprocess(load_data(path))


if __name__ == "__main__":
    data = load_clean_data()
    print(f"Properties: {len(data)}")
    print("\nMissing values in new columns:")
    print(data[["price_inr", "city", "locality", "configuration", "bhk",
                "property_type", "area_sqft", "price_per_sqft"]].isna().sum())
    print("\nCities:")
    print(data["city"].value_counts())
    print("\nProperty types:")
    print(data["property_type"].value_counts())