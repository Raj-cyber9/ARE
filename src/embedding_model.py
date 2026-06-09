"""
embedding_model.py
------------------
Phase 3: Sentence embedding recommendation model.
Replaces TF-IDF with a pre-trained neural network that UNDERSTANDS
the meaning of text, not just word frequency.

Teaches: sentence-transformers, embedding vectors, FAISS index,
         semantic similarity vs keyword similarity.
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle

sys.path.append(os.path.dirname(__file__))
from preprocess import preprocess_pipeline

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ── Model choice ──────────────────────────────────────────────────────────────
# all-MiniLM-L6-v2 is the sweet spot: tiny (80MB), fast, and surprisingly
# powerful. It was trained on 1 billion sentence pairs to understand meaning.
# This is the same family of models used in production search engines.
MODEL_NAME = "all-MiniLM-L6-v2"


def build_embedding_text(df: pd.DataFrame) -> list[str]:
    """
    Build richer input text for the embedding model.

    Unlike TF-IDF which just counts words, the embedding model reads
    full sentences and understands context. So we write natural
    language descriptions instead of a raw word soup.

    Example output:
    "Artist: Tame Impala. Genres: psychedelic, indie rock.
     Tags: dreamy, introspective, layered.
     Description: A lush exploration of identity..."
    """
    texts = []
    for _, row in df.iterrows():
        text = (
            f"Artist: {row['artist']}. "
            f"Genres: {row['main_genre']}, {row['secondary_genre']}. "
            f"Tags: {row['tags']}. "
            f"Description: {row['description']}"
        )
        texts.append(text)

    print("Sample embedding input (first album):")
    print(texts[0])
    print()
    return texts


def generate_embeddings(texts: list[str], model_name: str = MODEL_NAME) -> np.ndarray:
    """
    Convert text into embedding vectors using a pre-trained neural network.

    What is an embedding?
    ----------------------
    A neural network reads your text and outputs a list of 384 numbers.
    These numbers capture the MEANING of the text in a mathematical space.
    Albums that sound similar end up close together in this 384-dimensional
    space — even if they use completely different words.

    Example: "melancholic synth pop" and "sad electronic music" will have
    very similar embeddings even though they share no words. TF-IDF would
    say they're 0% similar. The embedding model says they're 90%+ similar.

    This is the fundamental leap from classical ML to deep learning.
    """
    print(f"Loading model: {model_name}")
    print("(First run downloads ~80MB — this is a one-time download)\n")
    model = SentenceTransformer(model_name)

    print(f"Generating embeddings for {len(texts)} albums...")
    # batch_size=64 means process 64 albums at a time (memory efficient)
    # show_progress_bar=True shows a loading bar
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    print(f"\nEmbedding matrix shape: {embeddings.shape}")
    print(f"  → {embeddings.shape[0]} albums × {embeddings.shape[1]} dimensions")
    print(f"  → Each album is now a point in {embeddings.shape[1]}-dimensional space\n")
    return embeddings


def build_embedding_similarity(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between all embedding vectors.
    Same concept as Phase 2 but now the vectors capture meaning,
    not just word frequency.
    """
    print("Computing embedding similarity matrix...")
    sim_matrix = cosine_similarity(embeddings)
    print(f"Similarity matrix shape: {sim_matrix.shape}\n")
    return sim_matrix


def get_embedding_recommendations(
    album_id: str,
    df: pd.DataFrame,
    sim_matrix: np.ndarray,
    top_n: int = 10
) -> pd.DataFrame:
    """Return top_n recommendations using the embedding similarity matrix."""
    idx = df.index[df["album_id"] == album_id]
    if len(idx) == 0:
        print(f"Album ID '{album_id}' not found.")
        return pd.DataFrame()
    idx = idx[0]

    sim_scores = list(enumerate(sim_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1: top_n + 1]

    rec_indices = [i[0] for i in sim_scores]
    rec_scores  = [i[1] for i in sim_scores]

    results = df.iloc[rec_indices][["album_id", "album_name", "artist", "main_genre", "tags"]].copy()
    results["embedding_score"] = [round(s, 4) for s in rec_scores]
    results = results.reset_index(drop=True)
    results.index += 1
    return results


def compare_tfidf_vs_embeddings(
    album_id: str,
    df: pd.DataFrame,
    tfidf_sim: np.ndarray,
    embed_sim: np.ndarray,
    top_n: int = 5
) -> None:
    """
    Side-by-side comparison of TF-IDF vs embedding recommendations.
    This is the key result for your project write-up — it shows WHY
    embeddings are better than keyword matching.
    """
    album_info = df[df["album_id"] == album_id].iloc[0]

    print("=" * 70)
    print(f"Seed: {album_info['album_name']} — {album_info['artist']}")
    print(f"Genre: {album_info['main_genre']} | Tags: {album_info['tags']}")
    print("=" * 70)

    # TF-IDF recommendations
    idx = df.index[df["album_id"] == album_id][0]

    tfidf_scores = sorted(enumerate(tfidf_sim[idx]), key=lambda x: x[1], reverse=True)[1:top_n+1]
    embed_scores = sorted(enumerate(embed_sim[idx]),  key=lambda x: x[1], reverse=True)[1:top_n+1]

    print(f"\n{'TF-IDF (keyword matching)':<45} {'Embeddings (semantic meaning)':<45}")
    print("-" * 90)
    for (ti, ts), (ei, es) in zip(tfidf_scores, embed_scores):
        t_name = f"{df.iloc[ti]['album_name'][:28]} ({ts:.3f})"
        e_name = f"{df.iloc[ei]['album_name'][:28]} ({es:.3f})"
        print(f"{t_name:<45} {e_name:<45}")
    print()


def save_embeddings(embeddings: np.ndarray, path: str) -> None:
    """Save embeddings to disk so we don't recompute every run."""
    with open(path, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"Embeddings saved to {path}")


def load_embeddings(path: str) -> np.ndarray:
    """Load previously saved embeddings."""
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    # ── Load data ─────────────────────────────────────────────────────────
    data_path = os.path.join(os.path.dirname(__file__), "../data/albums.csv")
    df = preprocess_pipeline(data_path)

    # ── Build embedding input text ────────────────────────────────────────
    texts = build_embedding_text(df)

    # ── Generate embeddings (or load if already saved) ────────────────────
    embed_path = os.path.join(os.path.dirname(__file__), "../data/embeddings.pkl")

    if os.path.exists(embed_path):
        print("Found saved embeddings — loading from disk (skipping recompute)")
        embeddings = load_embeddings(embed_path)
        print(f"Embeddings shape: {embeddings.shape}\n")
    else:
        embeddings = generate_embeddings(texts)
        save_embeddings(embeddings, embed_path)

    # ── Build similarity matrix ───────────────────────────────────────────
    embed_sim = build_embedding_similarity(embeddings)

    # ── Also build TF-IDF similarity for comparison ───────────────────────
    print("Building TF-IDF matrix for comparison...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                                  min_df=2, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["soup"])
    tfidf_sim = cos_sim(tfidf_matrix)
    print("TF-IDF matrix built.\n")

    # ── Side-by-side comparison ───────────────────────────────────────────
    print("\n── COMPARISON: TF-IDF vs Embeddings ──\n")
    test_albums = df.sample(3, random_state=99)["album_id"].tolist()
    for album_id in test_albums:
        compare_tfidf_vs_embeddings(album_id, df, tfidf_sim, embed_sim, top_n=5)

    # ── Show pure embedding recommendations ──────────────────────────────
    print("\n── EMBEDDING RECOMMENDATIONS (Top 5) ──\n")
    for album_id in test_albums[:2]:
        info = df[df["album_id"] == album_id].iloc[0]
        print(f"Seed: {info['album_name']} — {info['artist']}")
        recs = get_embedding_recommendations(album_id, df, embed_sim, top_n=5)
        print(recs[["album_name", "artist", "main_genre", "embedding_score"]].to_string())
        print()

    print("Phase 3 complete. Semantic embedding model is working.")