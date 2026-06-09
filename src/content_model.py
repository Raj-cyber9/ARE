"""
content_model.py
----------------
Phase 2: TF-IDF content-based recommendation model.
Teaches: TF-IDF vectorization, cosine similarity, building a
         ranked recommendation function from scratch.
"""

import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(__file__))
from preprocess import preprocess_pipeline

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_tfidf_matrix(df: pd.DataFrame):
    """
    Convert the 'soup' column into a TF-IDF matrix.

    TF-IDF stands for Term Frequency - Inverse Document Frequency.
    - TF:  how often a word appears in THIS album's soup
    - IDF: how rare that word is across ALL albums
    - Result: words that are unique to an album get high scores.
              common words like 'the' get low scores automatically.

    Returns:
        tfidf_matrix : sparse matrix of shape (500, vocab_size)
        vectorizer   : fitted TfidfVectorizer (needed to transform new text later)
    """
    vectorizer = TfidfVectorizer(
        max_features=5000,      # only keep the top 5000 most important words
        ngram_range=(1, 2),     # use single words AND two-word phrases e.g. "indie rock"
        min_df=2,               # ignore words that appear in fewer than 2 albums
        stop_words="english"    # remove filler words: the, a, is, are, etc.
    )

    tfidf_matrix = vectorizer.fit_transform(df["soup"])

    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")
    print(f"  → {tfidf_matrix.shape[0]} albums × {tfidf_matrix.shape[1]} unique terms\n")

    # Show the top terms for the first album so you can see what it captured
    feature_names = vectorizer.get_feature_names_out()
    first_album_vector = tfidf_matrix[0].toarray()[0]
    top_indices = first_album_vector.argsort()[-10:][::-1]
    print(f"Top TF-IDF terms for '{df['album_name'].iloc[0]}' by {df['artist'].iloc[0]}:")
    for idx in top_indices:
        if first_album_vector[idx] > 0:
            print(f"  {feature_names[idx]:<25} {first_album_vector[idx]:.4f}")
    print()

    return tfidf_matrix, vectorizer


def build_similarity_matrix(tfidf_matrix) -> np.ndarray:
    """
    Compute cosine similarity between every pair of albums.

    Cosine similarity measures the ANGLE between two vectors, not their size.
    - Score of 1.0 = identical direction = very similar albums
    - Score of 0.0 = perpendicular = nothing in common

    Why cosine and not euclidean distance?
    Because album descriptions vary in length. A long description has
    more words and would naturally appear "further" in euclidean space
    even if it describes the same style. Cosine ignores vector length.

    Result: a 500×500 matrix where entry [i][j] = similarity of album i and j
    """
    print("Computing cosine similarity matrix...")
    similarity_matrix = cosine_similarity(tfidf_matrix)
    print(f"Similarity matrix shape: {similarity_matrix.shape}")
    print(f"  → Every album compared to every other album\n")
    return similarity_matrix


def get_tfidf_recommendations(
    album_id: str,
    df: pd.DataFrame,
    similarity_matrix: np.ndarray,
    top_n: int = 10
) -> pd.DataFrame:
    """
    Given an album_id, return the top_n most similar albums.

    Steps:
    1. Find the row index for this album_id
    2. Pull that row from the similarity matrix (scores vs all other albums)
    3. Sort by score descending
    4. Return the top N (excluding the album itself)
    """
    # Step 1: find the integer index for this album_id
    idx = df.index[df["album_id"] == album_id]
    if len(idx) == 0:
        print(f"Album ID '{album_id}' not found.")
        return pd.DataFrame()
    idx = idx[0]

    # Step 2: get similarity scores for this album vs all others
    sim_scores = list(enumerate(similarity_matrix[idx]))

    # Step 3: sort by similarity score, highest first
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Step 4: skip index 0 (that's the album itself with score 1.0)
    sim_scores = sim_scores[1: top_n + 1]

    # Step 5: build a results DataFrame
    rec_indices = [i[0] for i in sim_scores]
    rec_scores  = [i[1] for i in sim_scores]

    results = df.iloc[rec_indices][["album_id", "album_name", "artist", "main_genre", "tags"]].copy()
    results["similarity_score"] = [round(s, 4) for s in rec_scores]
    results = results.reset_index(drop=True)
    results.index += 1  # start ranking from 1

    return results


def run_demo(df: pd.DataFrame, similarity_matrix: np.ndarray) -> None:
    """Run a quick demo showing recommendations for 3 different albums."""
    test_albums = df.sample(3, random_state=7)["album_id"].tolist()

    for album_id in test_albums:
        album_info = df[df["album_id"] == album_id].iloc[0]
        print("=" * 65)
        print(f"Seed album : {album_info['album_name']}")
        print(f"Artist     : {album_info['artist']}")
        print(f"Genre      : {album_info['main_genre']} / {album_info['secondary_genre']}")
        print(f"Tags       : {album_info['tags']}")
        print()
        print("Top 5 recommendations:")
        recs = get_tfidf_recommendations(album_id, df, similarity_matrix, top_n=5)
        print(recs[["album_name", "artist", "main_genre", "similarity_score"]].to_string())
        print()


if __name__ == "__main__":
    # ── Load and preprocess data ──────────────────────────────────────────
    data_path = os.path.join(os.path.dirname(__file__), "../data/albums.csv")
    df = preprocess_pipeline(data_path)

    # ── Build TF-IDF matrix ───────────────────────────────────────────────
    tfidf_matrix, vectorizer = build_tfidf_matrix(df)

    # ── Build similarity matrix ───────────────────────────────────────────
    similarity_matrix = build_similarity_matrix(tfidf_matrix)

    # ── Run demo ──────────────────────────────────────────────────────────
    run_demo(df, similarity_matrix)

    print("Phase 2 complete. TF-IDF content model is working.")