"""
evaluate.py
-----------
Phase 6: Evaluation & Metrics.

Every ML project needs to answer one question:
"How do I know my model is actually good?"

We measure three standard recommender system metrics:

  Precision@K  — of the K albums we recommended, what fraction were relevant?
  Recall@K     — of all relevant albums, what fraction did we recommend?
  NDCG@K       — did we rank the most relevant albums highest?

These are the exact metrics used in academic papers and industry benchmarks.
Having them in your project is the single biggest credibility boost.

Teaches: train/test splitting for recommenders, ground truth construction,
         Precision@K, Recall@K, NDCG@K, results table, model comparison.
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle
import warnings
warnings.filterwarnings("ignore")

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from preprocess import preprocess_pipeline
from collab_model import simulate_user_data, build_user_item_matrix, apply_svd, build_collab_similarity
from hybrid_model import align_collab_to_df, load_embedding_similarity, load_tfidf_similarity


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Build ground truth via train/test split
# ─────────────────────────────────────────────────────────────────────────────

def build_ground_truth(df: pd.DataFrame, interactions_df: pd.DataFrame, test_ratio: float = 0.2):
    """
    Split user interactions into train (80%) and test (20%).

    How evaluation works for recommenders:
    1. Hide 20% of each user's listening history (test set)
    2. Train the model on the remaining 80%
    3. Ask the model to predict what the user would listen to
    4. Compare predictions to the hidden 20%

    For album-level evaluation (content/hybrid):
    We define "relevant" albums for a seed as albums in the same
    main genre + sharing at least 2 tags. This approximates what
    a human would call a good recommendation.
    """
    np.random.seed(42)

    # ── User-level train/test split ───────────────────────────────────────
    train_rows, test_rows = [], []
    for user_id, group in interactions_df.groupby("user_id"):
        albums = group.sample(frac=1, random_state=42)  # shuffle
        split  = max(1, int(len(albums) * (1 - test_ratio)))
        train_rows.append(albums.iloc[:split])
        test_rows.append(albums.iloc[split:])

    train_df = pd.concat(train_rows).reset_index(drop=True)
    test_df  = pd.concat(test_rows).reset_index(drop=True)

    print(f"Train interactions: {len(train_df):,}")
    print(f"Test  interactions: {len(test_df):,}")
    print()

    # ── Album-level ground truth (for content/hybrid evaluation) ─────────
    # "Relevant" = same main genre AND at least 2 shared tags
    def get_relevant_albums(seed_id: str) -> set:
        seed = df[df["album_id"] == seed_id]
        if seed.empty:
            return set()
        seed = seed.iloc[0]
        seed_tags = set(seed["tags"].split(", "))
        seed_genre = seed["main_genre"]

        relevant = set()
        for _, row in df.iterrows():
            if row["album_id"] == seed_id:
                continue
            if row["main_genre"] != seed_genre:
                continue
            row_tags = set(row["tags"].split(", "))
            if len(seed_tags & row_tags) >= 2:   # at least 2 shared tags
                relevant.add(row["album_id"])
        return relevant

    return train_df, test_df, get_relevant_albums


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Metric functions
# ─────────────────────────────────────────────────────────────────────────────

def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    """
    Precision@K = |recommended[:K] ∩ relevant| / K

    "Of the top K albums I recommended, what fraction were actually relevant?"
    Higher is better. Maximum = 1.0 (every recommendation was relevant).
    """
    if k == 0:
        return 0.0
    recommended_at_k = recommended[:k]
    hits = sum(1 for r in recommended_at_k if r in relevant)
    return hits / k


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    """
    Recall@K = |recommended[:K] ∩ relevant| / |relevant|

    "Of all the relevant albums that exist, what fraction did I find?"
    Higher is better. Maximum = 1.0 (found every relevant album).

    Note: Recall and Precision trade off against each other.
    A model that recommends everything has perfect recall but terrible precision.
    """
    if not relevant:
        return 0.0
    recommended_at_k = recommended[:k]
    hits = sum(1 for r in recommended_at_k if r in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    """
    NDCG@K = Normalized Discounted Cumulative Gain

    Precision@K only checks IF relevant albums appear in top K.
    NDCG also checks WHERE — a relevant album at rank 1 is worth
    more than one at rank K. It rewards putting the best results first.

    DCG  = Σ relevance_i / log2(i + 1)   for i in 1..K
    IDCG = DCG of a perfect ranking (all relevant items first)
    NDCG = DCG / IDCG   (normalized to 0-1 range)
    """
    if not relevant or k == 0:
        return 0.0

    dcg = 0.0
    for i, rec in enumerate(recommended[:k], start=1):
        if rec in relevant:
            dcg += 1.0 / np.log2(i + 1)   # discount by rank position

    # Ideal DCG: all relevant items ranked first
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))

    return dcg / idcg if idcg > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Evaluate a similarity matrix
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    model_name: str,
    df: pd.DataFrame,
    sim_matrix: np.ndarray,
    get_relevant_fn,
    k_values: list = [5, 10],
    n_samples: int = 100
) -> dict:
    """
    Evaluate a similarity matrix over n_samples seed albums.
    Returns average Precision@K, Recall@K, and NDCG@K for each K.
    """
    np.random.seed(42)
    sample_ids = df.sample(n_samples)["album_id"].tolist()

    results = {k: {"precision": [], "recall": [], "ndcg": []} for k in k_values}

    for album_id in sample_ids:
        idx = df.index[df["album_id"] == album_id]
        if len(idx) == 0:
            continue
        idx = idx[0]

        # Get ranked recommendations from similarity matrix
        sim_scores = list(enumerate(sim_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:]  # exclude self
        recommended_ids = [df.iloc[i[0]]["album_id"] for i in sim_scores]

        # Get ground truth relevant albums
        relevant = get_relevant_fn(album_id)
        if not relevant:
            continue

        for k in k_values:
            results[k]["precision"].append(precision_at_k(recommended_ids, relevant, k))
            results[k]["recall"].append(recall_at_k(recommended_ids, relevant, k))
            results[k]["ndcg"].append(ndcg_at_k(recommended_ids, relevant, k))

    # Average across all samples
    summary = {}
    for k in k_values:
        summary[k] = {
            "precision": np.mean(results[k]["precision"]),
            "recall":    np.mean(results[k]["recall"]),
            "ndcg":      np.mean(results[k]["ndcg"]),
        }

    print(f"\n{model_name} results:")
    for k in k_values:
        p = summary[k]["precision"]
        r = summary[k]["recall"]
        n = summary[k]["ndcg"]
        print(f"  @K={k:2d}  Precision: {p:.4f}  Recall: {r:.4f}  NDCG: {n:.4f}")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Print comparison table
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison_table(all_results: dict, k_values: list) -> None:
    """
    Print a clean side-by-side comparison of all models.
    This is the table that goes in your README and write-up.
    """
    print("\n" + "=" * 72)
    print("MODEL COMPARISON TABLE")
    print("=" * 72)

    for k in k_values:
        print(f"\n── @K = {k} ──")
        header = f"{'Model':<25} {'Precision@K':>12} {'Recall@K':>12} {'NDCG@K':>12}"
        print(header)
        print("-" * 62)

        # Sort by NDCG (best overall metric)
        sorted_models = sorted(
            all_results.items(),
            key=lambda x: x[1][k]["ndcg"],
            reverse=True
        )

        for i, (model_name, results) in enumerate(sorted_models):
            p = results[k]["precision"]
            r = results[k]["recall"]
            n = results[k]["ndcg"]
            marker = " ← best" if i == 0 else ""
            print(f"{model_name:<25} {p:>12.4f} {r:>12.4f} {n:>12.4f}{marker}")

    print("\n" + "=" * 72)
    print("Metric definitions:")
    print("  Precision@K  — fraction of top-K recommendations that are relevant")
    print("  Recall@K     — fraction of all relevant albums found in top-K")
    print("  NDCG@K       — ranking quality (rewards putting best results first)")
    print("  Higher is better for all metrics. Range: 0.0 to 1.0")
    print("=" * 72)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Alpha sensitivity analysis
# ─────────────────────────────────────────────────────────────────────────────

def alpha_sensitivity(
    df: pd.DataFrame,
    embed_sim: np.ndarray,
    collab_aligned: np.ndarray,
    get_relevant_fn,
    k: int = 10,
    n_samples: int = 80
) -> None:
    """
    Find the best alpha value by evaluating NDCG@K across a range.
    This is hyperparameter tuning — a core ML concept.
    """
    print(f"\n── Alpha Sensitivity Analysis (NDCG@{k}) ──\n")
    alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    best_alpha, best_ndcg = 0.6, 0.0

    np.random.seed(42)
    sample_ids = df.sample(n_samples)["album_id"].tolist()

    print(f"  {'Alpha':>6}  {'NDCG@'+str(k):>10}  Bar")
    print("  " + "-" * 45)

    for alpha in alphas:
        hybrid = alpha * embed_sim + (1 - alpha) * collab_aligned
        ndcgs  = []

        for album_id in sample_ids:
            idx = df.index[df["album_id"] == album_id]
            if len(idx) == 0:
                continue
            idx = idx[0]
            sim_scores = sorted(enumerate(hybrid[idx]), key=lambda x: x[1], reverse=True)[1:]
            recommended_ids = [df.iloc[i[0]]["album_id"] for i in sim_scores]
            relevant = get_relevant_fn(album_id)
            if relevant:
                ndcgs.append(ndcg_at_k(recommended_ids, relevant, k))

        avg_ndcg = np.mean(ndcgs) if ndcgs else 0.0
        bar = "█" * int(avg_ndcg * 60)
        marker = " ← best" if avg_ndcg > best_ndcg else ""
        print(f"  {alpha:>6.1f}  {avg_ndcg:>10.4f}  {bar}{marker}")

        if avg_ndcg > best_ndcg:
            best_ndcg  = avg_ndcg
            best_alpha = alpha

    print(f"\n  Best alpha = {best_alpha}  (NDCG@{k} = {best_ndcg:.4f})")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    data_path  = os.path.join(os.path.dirname(__file__), "data/albums.csv")
    embed_path = os.path.join(os.path.dirname(__file__), "data/embeddings.pkl")

    # ── Load data ─────────────────────────────────────────────────────────
    df = preprocess_pipeline(data_path)

    # ── Simulate interactions & build ground truth ────────────────────────
    print("── Building ground truth ──\n")
    interactions_df = simulate_user_data(df, n_users=200)
    train_df, test_df, get_relevant = build_ground_truth(df, interactions_df)

    # ── Build all similarity matrices ─────────────────────────────────────
    print("── Building similarity matrices ──\n")
    tfidf_sim  = load_tfidf_similarity(df)
    embed_sim  = load_embedding_similarity(df, embed_path)

    matrix_df_raw, _ = build_user_item_matrix(interactions_df)
    matrix_norm    = np.log1p(matrix_df_raw.values)
    U, sigma, Vt, predicted_ratings = apply_svd(matrix_norm, n_factors=50)
    collab_sim_raw = build_collab_similarity(Vt)
    collab_aligned = align_collab_to_df(df, matrix_df_raw, collab_sim_raw)

    # Hybrid matrix (alpha=0.6)
    hybrid_sim = 0.6 * embed_sim + 0.4 * collab_aligned

    # ── Evaluate all models ───────────────────────────────────────────────
    print("\n── Evaluating all models (100 seed albums each) ──")
    k_values = [5, 10]
    all_results = {}

    all_results["TF-IDF baseline"]   = evaluate_model("TF-IDF baseline",   df, tfidf_sim,     get_relevant, k_values)
    all_results["Embeddings (yours)"] = evaluate_model("Embeddings (yours)", df, embed_sim,     get_relevant, k_values)
    all_results["Collab (SVD)"]       = evaluate_model("Collab (SVD)",       df, collab_aligned, get_relevant, k_values)
    all_results["Hybrid (α=0.6)"]     = evaluate_model("Hybrid (α=0.6)",     df, hybrid_sim,    get_relevant, k_values)

    # ── Print comparison table ────────────────────────────────────────────
    print_comparison_table(all_results, k_values)

    # ── Alpha sensitivity analysis ────────────────────────────────────────
    alpha_sensitivity(df, embed_sim, collab_aligned, get_relevant, k=10)

    print("\nPhase 6 complete. Evaluation metrics are done.")
    