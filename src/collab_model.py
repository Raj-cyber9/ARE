"""
collab_model.py
---------------
Phase 4: Collaborative Filtering using SVD Matrix Factorization.

Content-based filtering asks: "What does this album SOUND like?"
Collaborative filtering asks:  "What do people who liked this album ALSO like?"

These are fundamentally different signals. A hybrid of both is what
Spotify, Netflix, and Amazon actually use in production.

Teaches: user-item matrices, matrix factorization, SVD,
         latent factors, cold start problem.
"""

import pandas as pd
import numpy as np
import os
import sys
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(os.path.dirname(__file__))
from preprocess import preprocess_pipeline


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Simulate user listening data
# ─────────────────────────────────────────────────────────────────────────────

def simulate_user_data(df: pd.DataFrame, n_users: int = 200) -> pd.DataFrame:
    """
    In a real system you'd have actual user play logs.
    We simulate realistic listening behaviour:

    - Users have genre preferences (a hip hop fan mostly listens to hip hop)
    - Popular albums get more listens (power law distribution)
    - Each user listens to 15–60 albums (sparse — most albums unheard)
    - Listen counts are noisy integers (1–100 plays per album)

    This simulates the SPARSITY of real recommendation data:
    500 albums × 200 users = 100,000 possible interactions
    but users only listen to ~2% of the catalog on average.
    """
    np.random.seed(42)

    genres = df["main_genre"].unique()
    interactions = []

    for user_id in range(n_users):
        # Each user has 1-3 favourite genres
        fav_genres = np.random.choice(genres, size=np.random.randint(1, 4), replace=False)

        # Albums in their favourite genres + some random discovery
        fav_albums = df[df["main_genre"].isin(fav_genres)]["album_id"].tolist()
        other_albums = df[~df["main_genre"].isin(fav_genres)]["album_id"].tolist()

        # Sample albums to listen to
        n_fav    = min(len(fav_albums), np.random.randint(10, 50))
        n_other  = min(len(other_albums), np.random.randint(2, 12))

        listened = (
            list(np.random.choice(fav_albums, size=n_fav, replace=False)) +
            list(np.random.choice(other_albums, size=n_other, replace=False))
        )

        for album_id in listened:
            # Favourite genre albums get higher play counts
            is_fav = df[df["album_id"] == album_id]["main_genre"].iloc[0] in fav_genres
            base_plays = np.random.randint(5, 100) if is_fav else np.random.randint(1, 20)
            interactions.append({
                "user_id": f"U{str(user_id+1).zfill(4)}",
                "album_id": album_id,
                "play_count": base_plays
            })

    interactions_df = pd.DataFrame(interactions)
    total = len(df) * n_users
    actual = len(interactions_df)
    sparsity = 1 - (actual / total)

    print(f"Simulated {n_users} users × {len(df)} albums")
    print(f"Total interactions: {actual:,} out of {total:,} possible")
    print(f"Sparsity: {sparsity:.1%} (most user-album pairs are empty — this is normal)\n")
    return interactions_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Build user-item matrix
# ─────────────────────────────────────────────────────────────────────────────

def build_user_item_matrix(interactions_df: pd.DataFrame):
    """
    Pivot the interactions into a matrix:
    - Rows    = users  (200)
    - Columns = albums (500)
    - Values  = play count (0 if not listened)

    This is the raw input to SVD.

    We also apply log normalization to play counts because a user who
    played an album 100 times shouldn't have 100x the weight of someone
    who played it once — the signal is "they liked it", not the raw count.
    """
    # Pivot to matrix
    matrix = interactions_df.pivot_table(
        index="user_id",
        columns="album_id",
        values="play_count",
        fill_value=0
    )

    # Log-normalize the play counts
    matrix_normalized = np.log1p(matrix.values)

    print(f"User-item matrix shape: {matrix.shape}")
    print(f"  → {matrix.shape[0]} users × {matrix.shape[1]} albums")
    density = np.count_nonzero(matrix.values) / matrix.values.size
    print(f"  → Matrix density: {density:.1%} (rest is zeros)\n")

    return matrix, matrix_normalized


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: SVD Matrix Factorization
# ─────────────────────────────────────────────────────────────────────────────

def apply_svd(matrix_normalized: np.ndarray, n_factors: int = 50):
    """
    SVD = Singular Value Decomposition.

    The big idea:
    We have a 200×500 matrix (users × albums), but most of it is zeros.
    SVD decomposes it into three smaller matrices:

        U  (200 × k)  — each user as k latent factors
        Σ  (k × k)    — importance of each factor
        Vt (k × 500)  — each album as k latent factors

    What are "latent factors"?
    Nobody labels them, but they end up representing things like:
      - Factor 1: "electronic vs acoustic"
      - Factor 2: "chill vs energetic"
      - Factor 3: "mainstream vs underground"
    The model discovers these patterns on its own from listening behaviour.

    k=50 means we compress the data into 50 hidden dimensions.
    Higher k = more detail but slower. 20-100 is typical.

    After SVD, we can reconstruct predicted ratings for ALL user-album
    pairs, including ones the user has never listened to. That's the
    recommendation signal.
    """
    print(f"Applying SVD with {n_factors} latent factors...")

    # Convert to sparse matrix for efficiency
    sparse_matrix = csr_matrix(matrix_normalized)

    # svds returns U, sigma, Vt
    # k = number of latent factors to keep
    U, sigma, Vt = svds(sparse_matrix, k=n_factors)

    # Convert sigma to diagonal matrix
    sigma_diag = np.diag(sigma)

    # Reconstruct predicted ratings for all users × albums
    predicted_ratings = np.dot(np.dot(U, sigma_diag), Vt)

    print(f"U shape  (users × factors): {U.shape}")
    print(f"Σ shape  (factors × factors): {sigma_diag.shape}")
    print(f"Vt shape (factors × albums): {Vt.shape}")
    print(f"Predicted ratings matrix: {predicted_ratings.shape}")
    print(f"  → Every blank cell now has a predicted score\n")

    return U, sigma, Vt, predicted_ratings


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Album-level collaborative similarity
# ─────────────────────────────────────────────────────────────────────────────

def build_collab_similarity(Vt: np.ndarray) -> np.ndarray:
    """
    Vt contains each album's latent factor representation.
    We transpose it so albums are rows, then compute cosine similarity.

    Albums that attract similar users will have similar latent vectors,
    so they'll appear close together in this similarity matrix.
    """
    # Vt is (factors × albums) — we want (albums × factors)
    album_factors = Vt.T
    print(f"Album latent factors shape: {album_factors.shape}")

    collab_sim = cosine_similarity(album_factors)
    print(f"Collaborative similarity matrix: {collab_sim.shape}\n")
    return collab_sim


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Recommendation functions
# ─────────────────────────────────────────────────────────────────────────────

def get_collab_recommendations(
    album_id: str,
    df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    collab_sim: np.ndarray,
    top_n: int = 10
) -> pd.DataFrame:
    """
    Return top_n collaborative recommendations for an album.
    Uses the latent factor similarity (albums liked by similar users).
    """
    # Map album_id to index in the matrix columns
    album_cols = list(matrix_df.columns)
    if album_id not in album_cols:
        print(f"Album '{album_id}' not in interaction data (cold start problem).")
        return pd.DataFrame()

    col_idx = album_cols.index(album_id)
    sim_scores = list(enumerate(collab_sim[col_idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1: top_n + 1]

    rec_album_ids = [album_cols[i[0]] for i in sim_scores]
    rec_scores    = [i[1] for i in sim_scores]

    results = df[df["album_id"].isin(rec_album_ids)].copy()
    score_map = dict(zip(rec_album_ids, rec_scores))
    results["collab_score"] = results["album_id"].map(score_map)
    results = results.sort_values("collab_score", ascending=False)
    results = results[["album_id", "album_name", "artist", "main_genre", "collab_score"]]
    results = results.reset_index(drop=True)
    results.index += 1
    return results


def get_user_recommendations(
    user_id: str,
    df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    predicted_ratings: np.ndarray,
    top_n: int = 10
) -> pd.DataFrame:
    """
    Return top_n album recommendations for a specific USER.
    Uses predicted ratings from SVD reconstruction.
    Only recommends albums the user hasn't already listened to.
    """
    user_ids = list(matrix_df.index)
    album_ids = list(matrix_df.columns)

    if user_id not in user_ids:
        print(f"User '{user_id}' not found.")
        return pd.DataFrame()

    user_idx = user_ids.index(user_id)

    # Get predicted scores for all albums
    user_predictions = predicted_ratings[user_idx]

    # Mask out albums the user already listened to
    already_listened = matrix_df.iloc[user_idx].values > 0
    user_predictions[already_listened] = -999  # exclude these

    # Get top N
    top_indices = user_predictions.argsort()[::-1][:top_n]
    top_album_ids = [album_ids[i] for i in top_indices]
    top_scores = [user_predictions[i] for i in top_indices]

    results = df[df["album_id"].isin(top_album_ids)].copy()
    score_map = dict(zip(top_album_ids, top_scores))
    results["predicted_score"] = results["album_id"].map(score_map)
    results = results.sort_values("predicted_score", ascending=False)
    results = results[["album_id", "album_name", "artist", "main_genre", "predicted_score"]]
    results = results.reset_index(drop=True)
    results.index += 1
    return results


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "../data/albums.csv")
    df = preprocess_pipeline(data_path)

    # Step 1: simulate user data
    print("── STEP 1: Simulate user interactions ──\n")
    interactions_df = simulate_user_data(df, n_users=200)

    # Step 2: build user-item matrix
    print("── STEP 2: Build user-item matrix ──\n")
    matrix_df, matrix_norm = build_user_item_matrix(interactions_df)

    # Step 3: apply SVD
    print("── STEP 3: Apply SVD Matrix Factorization ──\n")
    U, sigma, Vt, predicted_ratings = apply_svd(matrix_norm, n_factors=50)

    # Step 4: build collaborative similarity
    print("── STEP 4: Build album collaborative similarity ──\n")
    collab_sim = build_collab_similarity(Vt)

    # Step 5: demo album-level recommendations
    print("── STEP 5: Album-based collaborative recommendations ──\n")
    test_albums = df.sample(2, random_state=11)["album_id"].tolist()
    for album_id in test_albums:
        info = df[df["album_id"] == album_id].iloc[0]
        print(f"Seed: {info['album_name']} — {info['artist']} ({info['main_genre']})")
        recs = get_collab_recommendations(album_id, df, matrix_df, collab_sim, top_n=5)
        if not recs.empty:
            print(recs.to_string())
        print()

    # Step 6: demo user-level recommendations
    print("── STEP 6: User-based recommendations ──\n")
    sample_user = list(matrix_df.index)[0]
    print(f"Recommendations for {sample_user}:")
    user_recs = get_user_recommendations(sample_user, df, matrix_df, predicted_ratings, top_n=5)
    print(user_recs.to_string())

    print("\nPhase 4 complete. Collaborative filtering model is working.")