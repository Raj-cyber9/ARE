import pandas as pd
import numpy as np
import re
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Load the albums CSV and do a quick sanity check."""
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} albums with {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}\n")
    return df


def check_missing(df: pd.DataFrame) -> None:
    """Print a report of missing values per column."""
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("No missing values found.")
    else:
        print("Missing values:")
        print(missing[missing > 0])
    print()


def clean_text(text: str) -> str:
    """
    Lowercase, remove punctuation, strip extra whitespace.
    This is called on every text field before vectorization.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # keep only letters, digits, spaces
    text = re.sub(r"\s+", " ", text).strip()     # collapse multiple spaces
    return text


def build_soup(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a single 'soup' column that combines all text features.
    We repeat important fields (artist, main_genre) to give them
    higher weight when TF-IDF calculates term importance.

    This is a key feature engineering decision — the soup is what
    the model actually reads to understand each album.
    """
    df = df.copy()

    # Clean each text column individually
    df["artist_clean"]     = df["artist"].apply(clean_text)
    df["main_genre_clean"] = df["main_genre"].apply(clean_text)
    df["sec_genre_clean"]  = df["secondary_genre"].apply(clean_text)
    df["tags_clean"]       = df["tags"].apply(clean_text)
    df["desc_clean"]       = df["description"].apply(clean_text)

    # Build soup: repeat artist and main_genre 3x to boost their weight
    df["soup"] = (
        df["artist_clean"] + " " +
        df["artist_clean"] + " " +          # repeated for weight
        df["artist_clean"] + " " +          # repeated for weight
        df["main_genre_clean"] + " " +
        df["main_genre_clean"] + " " +      # repeated for weight
        df["sec_genre_clean"] + " " +
        df["tags_clean"] + " " +
        df["desc_clean"]
    )

    print("Sample soup (first album):")
    print(df["soup"].iloc[0])
    print()
    return df


def normalize_play_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Play counts are heavily skewed (a few albums have millions of plays).
    We apply log normalization so they're usable as a signal later
    in the hybrid model.
    """
    df = df.copy()
    df["play_count_log"] = np.log1p(df["play_count"])  # log(1 + x) handles zeros
    df["play_count_norm"] = (
        (df["play_count_log"] - df["play_count_log"].min()) /
        (df["play_count_log"].max() - df["play_count_log"].min())
    )
    print(f"Play count range: {df['play_count'].min()} to {df['play_count'].max():,}")
    print(f"Normalized range: {df['play_count_norm'].min():.3f} to {df['play_count_norm'].max():.3f}")
    print()
    return df


def preprocess_pipeline(filepath: str) -> pd.DataFrame:
    """
    Full preprocessing pipeline. Call this from any other module.
    Returns a clean, feature-rich DataFrame ready for modeling.
    """
    df = load_data(filepath)
    check_missing(df)
    df = build_soup(df)
    df = normalize_play_counts(df)
    return df


if __name__ == "__main__":
    # Run this file directly to test the pipeline
    data_path = os.path.join(os.path.dirname(__file__), "../data/albums.csv")
    df = preprocess_pipeline(data_path)
    print(f"Final DataFrame shape: {df.shape}")
    print(f"New columns added: {['artist_clean', 'main_genre_clean', 'tags_clean', 'desc_clean', 'soup', 'play_count_log', 'play_count_norm']}")