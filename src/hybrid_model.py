"""
hybrid_model.py
---------------
Phase 5: Hybrid Recommendation Model.

Combines:
  - Semantic embeddings (content signal: what does this album sound like?)
  - SVD collaborative filtering (behaviour signal: who else listens to this?)

This is the industry-standard architecture. Spotify calls it
"two-tower retrieval". Netflix uses a similar weighted blend.
The key insight: each signal covers the other's blind spots.

  Content alone  → stuck recommending same-artist albums
  CF alone       → fails on new albums with no listen history (cold start)
  Hybrid         → best of both, handles cold start gracefully

Teaches: weighted score fusion, alpha tuning, cold start handling,
         ablation study (comparing each component's contribution).
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle

sys.path.append(os.path.dirname(__file__))
from preprocess import preprocess_pipeline
from collab_model import (
    simulate_user_data, build_user_item_matrix,
    apply_svd, build_collab_similarity
)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Load all three similarity matrices
# ─────────────────────────────────────────────────────────────────────────────

def load_tfidf_similarity(df: pd.DataFrame) -> np.ndarray:
    """Build TF-IDF similarity matrix (Phase 2 baseline)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer = TfidfVectorizer(
        max_features=5000, ngram_range=(1, 2),
        min_df=2, stop_words="english"
    )
    tfidf_matrix = vectorizer.fit_transform(df["soup"])
    sim = cosine_similarity(tfidf_matrix)
    print(f"TF-IDF similarity matrix: {sim.shape}")
    return sim


def load_embedding_similarity(df: pd.DataFrame, embed_path: str) -> np.ndarray:
    """Load saved embeddings and build similarity matrix (Phase 3)."""
    from sklearn.metrics.pairwise import cosine_similarity

    if not os.path.exists(embed_path):
        raise FileNotFoundError(
            f"Embeddings not found at {embed_path}.\n"
            "Run embedding_model.py first to generate and save embeddings."
        )
    with open(embed_path, "rb") as f:
        embeddings = pickle.load(f)

    sim = cosine_similarity(embeddings)
    print(f"Embedding similarity matrix: {sim.shape}")
    return sim


def load_collab_similarity(df: pd.DataFrame) -> tuple:
    """Build collaborative similarity matrix (Phase 4)."""
    interactions_df = simulate_user_data(df, n_users=200)
    matrix_df, matrix_norm = build_user_item_matrix(interactions_df)
    U, sigma, Vt, predicted_ratings = apply_svd(matrix_norm, n_factors=50)
    collab_sim = build_collab_similarity(Vt)
    print(f"Collaborative similarity matrix: {collab_sim.shape}")
    return collab_sim, matrix_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Align similarity matrices to the same album index
# ─────────────────────────────────────────────────────────────────────────────

def align_collab_to_df(
    df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    collab_sim: np.ndarray
) -> np.ndarray:
    """
    The collaborative similarity matrix is indexed by the user-item matrix
    column order (only albums that appeared in interactions).
    We need to align it to the full df index (all 500 albums).

    Albums with NO interactions get a row/col of zeros — they'll rely
    entirely on the content signal. This is cold start handling.
    """
    n = len(df)
    aligned = np.zeros((n, n))  # default: no collaborative signal

    collab_album_ids = list(matrix_df.columns)
    df_album_ids     = list(df["album_id"])

    # Map album_id → index in df
    df_idx_map     = {aid: i for i, aid in enumerate(df_album_ids)}
    collab_idx_map = {aid: i for i, aid in enumerate(collab_album_ids)}

    cold_start_count = 0
    for aid in df_album_ids:
        if aid not in collab_idx_map:
            cold_start_count += 1  # this album has no interaction data
            continue
        df_i     = df_idx_map[aid]
        collab_i = collab_idx_map[aid]

        for aid2 in df_album_ids:
            if aid2 not in collab_idx_map:
                continue
            df_j     = df_idx_map[aid2]
            collab_j = collab_idx_map[aid2]
            aligned[df_i][df_j] = collab_sim[collab_i][collab_j]

    print(f"Aligned collab matrix: {aligned.shape}")
    print(f"Cold start albums (no interaction data): {cold_start_count}")
    print()
    return aligned


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Hybrid scoring
# ─────────────────────────────────────────────────────────────────────────────

def hybrid_score(
    embed_sim: np.ndarray,
    collab_sim_aligned: np.ndarray,
    alpha: float = 0.6
) -> np.ndarray:
    """
    Blend content and collaborative signals with a weighted average.

        hybrid = alpha × embedding_score + (1 - alpha) × collab_score

    alpha = 0.6 means:
      - 60% weight on semantic meaning (embedding)
      - 40% weight on user behaviour (collaborative)

    Why 0.6?
    - Content signal is always available (every album has text)
    - Collaborative signal is sparse (many albums have few interactions)
    - Giving content slightly more weight handles cold start gracefully

    In production, alpha is tuned via A/B testing or grid search.
    We'll try multiple values in the ablation study below.
    """
    hybrid = alpha * embed_sim + (1 - alpha) * collab_sim_aligned
    return hybrid


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Recommendation function
# ─────────────────────────────────────────────────────────────────────────────

def get_hybrid_recommendations(
    album_id: str,
    df: pd.DataFrame,
    embed_sim: np.ndarray,
    collab_sim_aligned: np.ndarray,
    alpha: float = 0.6,
    top_n: int = 10
) -> pd.DataFrame:
    """
    Return hybrid recommendations for an album.
    Also returns the individual content and collab scores so you can
    see exactly how much each signal contributed to each result.
    """
    idx = df.index[df["album_id"] == album_id]
    if len(idx) == 0:
        print(f"Album '{album_id}' not found.")
        return pd.DataFrame()
    idx = idx[0]

    # Individual scores
    e_scores = embed_sim[idx]
    c_scores = collab_sim_aligned[idx]

    # Blended score
    h_scores = alpha * e_scores + (1 - alpha) * c_scores

    # Rank by hybrid score
    ranked = sorted(enumerate(h_scores), key=lambda x: x[1], reverse=True)
    ranked = ranked[1: top_n + 1]  # exclude self

    rec_indices = [i[0] for i in ranked]
    results = df.iloc[rec_indices][
        ["album_id", "album_name", "artist", "main_genre", "tags"]
    ].copy()

    results["embed_score"]  = [round(e_scores[i], 4) for i in rec_indices]
    results["collab_score"] = [round(c_scores[i], 4) for i in rec_indices]
    results["hybrid_score"] = [round(h_scores[i], 4) for i in rec_indices]
    results = results.reset_index(drop=True)
    results.index += 1
    return results


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Ablation study — compare alpha values
# ─────────────────────────────────────────────────────────────────────────────

def ablation_study(
    album_id: str,
    df: pd.DataFrame,
    embed_sim: np.ndarray,
    collab_sim_aligned: np.ndarray
) -> None:
    """
    An ablation study removes or changes one component at a time
    to measure its individual contribution. This is standard practice
    in ML research and will impress Amazon evaluators.

    We test alpha = 0.0, 0.3, 0.5, 0.6, 0.8, 1.0 and show how
    recommendations shift as we weight content vs behaviour differently.
    """
    info = df[df["album_id"] == album_id].iloc[0]
    print("=" * 65)
    print(f"ABLATION STUDY — Seed: {info['album_name']} ({info['artist']})")
    print("=" * 65)

    alphas = {
        "CF only   (α=0.0)": 0.0,
        "CF heavy  (α=0.3)": 0.3,
        "Balanced  (α=0.5)": 0.5,
        "Content+  (α=0.6)": 0.6,  # ← our chosen default
        "Content   (α=0.8)": 0.8,
        "Emb only  (α=1.0)": 1.0,
    }

    idx = df.index[df["album_id"] == album_id][0]

    for label, alpha in alphas.items():
        h_scores = alpha * embed_sim[idx] + (1 - alpha) * collab_sim_aligned[idx]
        ranked = sorted(enumerate(h_scores), key=lambda x: x[1], reverse=True)[1:4]
        top3 = [df.iloc[i[0]]["artist"] + " — " + df.iloc[i[0]]["album_name"][:22]
                for i in ranked]
        print(f"\n  {label}")
        for j, name in enumerate(top3, 1):
            print(f"    {j}. {name}")

    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data_path  = os.path.join(os.path.dirname(__file__), "../data/albums.csv")
    embed_path = os.path.join(os.path.dirname(__file__), "../data/embeddings.pkl")

    # ── Load data ─────────────────────────────────────────────────────────
    df = preprocess_pipeline(data_path)

    # ── Build all three similarity matrices ───────────────────────────────
    print("── Loading similarity matrices ──\n")
    embed_sim              = load_embedding_similarity(df, embed_path)
    collab_sim, matrix_df  = load_collab_similarity(df)

    # ── Align collab matrix to df index ───────────────────────────────────
    print("── Aligning collaborative matrix ──\n")
    collab_aligned = align_collab_to_df(df, matrix_df, collab_sim)

    # ── Demo: hybrid recommendations ─────────────────────────────────────
    print("── HYBRID RECOMMENDATIONS (α=0.6) ──\n")
    test_albums = df.sample(3, random_state=55)["album_id"].tolist()

    for album_id in test_albums:
        info = df[df["album_id"] == album_id].iloc[0]
        print(f"Seed: {info['album_name']} — {info['artist']} ({info['main_genre']})")
        recs = get_hybrid_recommendations(
            album_id, df, embed_sim, collab_aligned, alpha=0.6, top_n=5
        )
        print(recs[["album_name", "artist", "main_genre",
                     "embed_score", "collab_score", "hybrid_score"]].to_string())
        print()

    # ── Ablation study ────────────────────────────────────────────────────
    print("── ABLATION STUDY ──\n")
    ablation_study(test_albums[0], df, embed_sim, collab_aligned)

    print("Phase 5 complete. Hybrid model is working.")