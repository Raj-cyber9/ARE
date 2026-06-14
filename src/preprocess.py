import pandas as pd
import numpy as np
import re
import os

# loading the csv file 
def load_data(filepath: str) -> pd.DataFrame:
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} albums with {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}\n")
    return df

#check for the missing values within the dataframe
def check_missing(df: pd.DataFrame) -> None:
    
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("No missing values found.")
    else:
        print("Missing values:")
        print(missing[missing > 0])
    print()

#Lowercase, remove punctuation, strip extra whitespace.
def clean_text(text: str) -> str:
    """
    
    This is called on every text field before vectorization.
    """
    if not isinstance(text, str):   #return a empty string if the value of the cell is NAN otehrwise it would crash
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # keep only letters, digits, spaces
    text = re.sub(r"\s+", " ", text).strip()     # collapse multiple spaces
    return text

# the soup where each column i ngiver particular weight for proper TF IDF 
def build_soup(df: pd.DataFrame) -> pd.DataFrame:
   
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
        df["artist_clean"] + " " +          
        df["artist_clean"] + " " +          
        df["main_genre_clean"] + " " +
        df["main_genre_clean"] + " " +      
        df["sec_genre_clean"] + " " +
        df["tags_clean"] + " " +
        df["desc_clean"]
    )

    print("Sample soup (first album):")
    print(df["soup"].iloc[0])
    print()
    return df

# Play counts are heavily skewed (a few albums have millions of plays).We apply log normalization so they're usable as a signal later  in the hybrid model.
    
    
def normalize_play_counts(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()
    df["play_count_log"] = np.log1p(df["play_count"])  # log(1 + x) handles zeros
    df["play_count_norm"] = (
        (df["play_count_log"] - df["play_count_log"].min()) /        # scaling everything to 0-1
        (df["play_count_log"].max() - df["play_count_log"].min())
    )
    print(f"Play count range: {df['play_count'].min()} to {df['play_count'].max():,}")
    print(f"Normalized range: {df['play_count_norm'].min():.3f} to {df['play_count_norm'].max():.3f}")
    print()
    return df

# Full preprocessing pipeline. Call this from any other module. Returns a clean, feature-rich DataFrame ready for modelin
def preprocess_pipeline(filepath: str) -> pd.DataFrame:
    
    df = load_data(filepath)
    check_missing(df)
    df = build_soup(df)
    df = normalize_play_counts(df)
    return df


if __name__ == "__main__":
    
    data_path = os.path.join(os.path.dirname(__file__), "../data/albums.csv")
    df = preprocess_pipeline(data_path)
    print(f"Final DataFrame shape: {df.shape}")
    print(f"New columns added: {['artist_clean', 'main_genre_clean', 'tags_clean', 'desc_clean', 'soup', 'play_count_log', 'play_count_norm']}")