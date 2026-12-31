"""Stage 1: report the real structure of the dataset before writing any logic."""
from pathlib import Path

import pandas as pd

# Build the path from this file's location, so it works from any folder
CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "properties.csv"


def load_raw(path: Path) -> pd.DataFrame:
    """Read the CSV, falling back to latin-1 if it is not valid UTF-8."""
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def inspect(df: pd.DataFrame) -> None:
    """Print a compact summary that is cheap to copy into a chat."""
    print(f"Rows: {len(df)}, Columns: {df.shape[1]}")
    print(f"Fully duplicated rows: {df.duplicated().sum()}")

    for col in df.columns:
        series = df[col]
        samples = [str(v)[:80] for v in series.dropna().unique()[:6]]
        print(f"\n[{col!r}] dtype={series.dtype}, "
              f"missing={series.isna().sum()}, unique={series.nunique()}")
        print(f"  samples: {samples}")

    print("\nFirst 3 rows:")
    for _, row in df.head(3).iterrows():
        print({col: str(value)[:80] for col, value in row.items()})


if __name__ == "__main__":
    if not CSV_PATH.exists():
        raise SystemExit(f"File not found: {CSV_PATH}")
    inspect(load_raw(CSV_PATH))
