"""
app.py
------
Phase 7: Streamlit Web Demo.

A clean interactive UI that lets anyone try your recommendation system
without touching code. This is what you demo to Amazon evaluators.

Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import pickle

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from preprocess import preprocess_pipeline
from collab_model import simulate_user_data, build_user_item_matrix, apply_svd, build_collab_similarity
from hybrid_model import align_collab_to_df, load_embedding_similarity, load_tfidf_similarity


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Jamlist — Album Recommender",
    page_icon="🎵",
    layout="wide"
)


# ─────────────────────────────────────────────────────────────────────────────
# Load everything once and cache it
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading models...")
def load_all():
    data_path  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/albums.csv")
    embed_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data/embeddings.pkl")

    df = preprocess_pipeline(data_path)

    tfidf_sim  = load_tfidf_similarity(df)
    embed_sim  = load_embedding_similarity(df, embed_path)

    interactions_df          = simulate_user_data(df, n_users=200)
    matrix_df, matrix_norm   = build_user_item_matrix(interactions_df)
    U, sigma, Vt, _          = apply_svd(matrix_norm, n_factors=50)
    collab_sim_raw           = build_collab_similarity(Vt)
    collab_aligned           = align_collab_to_df(df, matrix_df, collab_sim_raw)

    return df, tfidf_sim, embed_sim, collab_aligned


def get_recommendations(album_id, df, sim_matrix, top_n=10):
    idx = df.index[df["album_id"] == album_id]
    if len(idx) == 0:
        return pd.DataFrame()
    idx = idx[0]
    sim_scores = sorted(enumerate(sim_matrix[idx]), key=lambda x: x[1], reverse=True)[1:top_n+1]
    rec_indices = [i[0] for i in sim_scores]
    rec_scores  = [round(i[1], 4) for i in sim_scores]
    results = df.iloc[rec_indices][["album_id", "album_name", "artist", "main_genre", "secondary_genre", "tags", "year"]].copy()
    results["score"] = rec_scores
    results = results.reset_index(drop=True)
    results.index += 1
    return results


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────

st.title("🎵 Jamlist — Album Recommendation Engine")
st.caption("A hybrid ML recommender combining semantic embeddings + collaborative filtering")

# Load models
df, tfidf_sim, embed_sim, collab_aligned = load_all()

# Sidebar controls
st.sidebar.header("⚙️ Controls")

model_choice = st.sidebar.radio(
    "Recommendation model",
    ["🔀 Hybrid (best)", "🧠 Embeddings only", "👥 Collaborative only", "📊 TF-IDF baseline"],
    index=0
)

alpha = 0.7
if model_choice == "🔀 Hybrid (best)":
    alpha = st.sidebar.slider("Content vs Behaviour weight (α)", 0.0, 1.0, 0.7, 0.05,
                               help="Higher = more content-based. Lower = more behaviour-based.")

top_n = st.sidebar.slider("Number of recommendations", 3, 20, 10)

st.sidebar.markdown("---")
st.sidebar.markdown("**Model guide:**")
st.sidebar.markdown("- 🔀 **Hybrid** — blends sound + behaviour")
st.sidebar.markdown("- 🧠 **Embeddings** — matches musical vibe")
st.sidebar.markdown("- 👥 **Collaborative** — what fans also like")
st.sidebar.markdown("- 📊 **TF-IDF** — keyword matching baseline")

# Album selector
st.markdown("### 🎧 Pick a seed album")

col1, col2 = st.columns([2, 1])

with col1:
    search = st.text_input("Search by artist or album name", placeholder="e.g. Tame Impala, Radiohead...")

with col2:
    genre_filter = st.selectbox("Filter by genre", ["All genres"] + sorted(df["main_genre"].unique().tolist()))

# Apply filters
filtered_df = df.copy()
if search:
    mask = (
        filtered_df["album_name"].str.contains(search, case=False, na=False) |
        filtered_df["artist"].str.contains(search, case=False, na=False)
    )
    filtered_df = filtered_df[mask]

if genre_filter != "All genres":
    filtered_df = filtered_df[filtered_df["main_genre"] == genre_filter]

if filtered_df.empty:
    st.warning("No albums match your search. Try a different query.")
    st.stop()

# Album dropdown
album_options = {
    f"{row['album_name']} — {row['artist']} ({row['main_genre']})": row["album_id"]
    for _, row in filtered_df.iterrows()
}

selected_label = st.selectbox("Select album", list(album_options.keys()))
selected_id    = album_options[selected_label]

# Show seed album info
seed = df[df["album_id"] == selected_id].iloc[0]

st.markdown("---")
st.markdown("#### 📀 Seed Album")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Album", seed["album_name"])
c2.metric("Artist", seed["artist"])
c3.metric("Genre", seed["main_genre"])
c4.metric("Year", seed["year"])

st.caption(f"**Tags:** {seed['tags']}")
st.caption(f"**Description:** {seed['description']}")

# Build similarity matrix based on model choice
if model_choice == "🔀 Hybrid (best)":
    sim_matrix = alpha * embed_sim + (1 - alpha) * collab_aligned
    model_label = f"Hybrid (α={alpha})"
elif model_choice == "🧠 Embeddings only":
    sim_matrix = embed_sim
    model_label = "Semantic Embeddings"
elif model_choice == "👥 Collaborative only":
    sim_matrix = collab_aligned
    model_label = "Collaborative Filtering (SVD)"
else:
    sim_matrix = tfidf_sim
    model_label = "TF-IDF Baseline"

# Get and display recommendations
st.markdown("---")
st.markdown(f"#### 🎯 Top {top_n} Recommendations — *{model_label}*")

recs = get_recommendations(selected_id, df, sim_matrix, top_n=top_n)

if recs.empty:
    st.error("Could not generate recommendations for this album.")
else:
    # Display as cards
    for i, row in recs.iterrows():
        with st.container():
            col_rank, col_info, col_score = st.columns([0.5, 6, 1.5])
            with col_rank:
                st.markdown(f"### {i}")
            with col_info:
                st.markdown(f"**{row['album_name']}** — {row['artist']}")
                st.caption(f"🎸 {row['main_genre']} / {row['secondary_genre']}  ·  🏷️ {row['tags']}  ·  📅 {row['year']}")
            with col_score:
                score_pct = int(row["score"] * 100)
                st.metric("Match", f"{score_pct}%")
        st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# Model comparison section
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
with st.expander("📊 See model comparison for this album"):
    st.markdown("*How each model ranks its top 5 for the same seed*")

    cols = st.columns(4)
    models = {
        "TF-IDF": tfidf_sim,
        "Embeddings": embed_sim,
        "Collab (SVD)": collab_aligned,
        "Hybrid": 0.7 * embed_sim + 0.3 * collab_aligned
    }

    for col, (name, matrix) in zip(cols, models.items()):
        with col:
            st.markdown(f"**{name}**")
            r = get_recommendations(selected_id, df, matrix, top_n=5)
            for j, row in r.iterrows():
                st.caption(f"{j}. {row['artist'][:15]} — {row['album_name'][:18]}")


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color: gray; font-size: 13px;'>"
    "Built with Python · Sentence Transformers · SVD · Streamlit · "
    "Jamlist Music Recommendation Engine"
    "</div>",
    unsafe_allow_html=True
)