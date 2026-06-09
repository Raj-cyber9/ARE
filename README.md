![alt text](image.png)
![alt text](image-1.png)
🎵 Jamlist — Hybrid Music Recommendation Engine
A production-grade album recommendation system combining semantic embeddings and collaborative filtering to power music discovery on the Jamlist platform.

🏆 Results
ModelPrecision@10Recall@10NDCG@10TF-IDF baseline0.01820.06070.0444Semantic Embeddings0.03070.11010.0794Collaborative Filtering (SVD)0.13640.44840.2665Hybrid (α=0.7)0.15450.52890.3469 ✅
The hybrid model achieves 7.8× improvement in NDCG@10 over the TF-IDF baseline.

🏗️ Architecture
Input: Album metadata (artist, genre, tags, description)
│
├──► TF-IDF Vectorizer (baseline)
│ └──► Cosine Similarity
│
├──► Sentence Transformer (all-MiniLM-L6-v2)
│ └──► Semantic Embedding Similarity ─┐
│ ├──► Weighted Hybrid Score
└──► User-Item Matrix ──► SVD (k=50 factors) │ (α=0.7 content +
└──► Latent Factor Similarity ─┘ 0.3 behaviour)
│
Ranked Recommendations

🔑 Key ML Concepts Demonstrated

Feature Engineering — soup-based text feature combining artist, genre, tags, description with weighted repetition
TF-IDF Vectorization — baseline keyword similarity with n-gram support
Sentence Embeddings — pre-trained transformer (all-MiniLM-L6-v2) for semantic similarity
Matrix Factorization — SVD decomposition of user-item interaction matrix into 50 latent factors
Hybrid Fusion — weighted blending of content and behavioural signals
Cold Start Handling — graceful fallback to content signal for new albums with no interaction history
Evaluation Metrics — Precision@K, Recall@K, NDCG@K with train/test split
Hyperparameter Tuning — alpha sensitivity analysis to find optimal content/behaviour blend
Ablation Study — component-wise contribution analysis across α ∈ {0.0 … 1.0}

📁 Project Structure
jamlist-recommender/
├── data/
│ ├── generate_data.py # Synthetic dataset generator (500 albums)
│ ├── albums.csv # Generated dataset
│ └── embeddings.pkl # Cached sentence-transformer embeddings
├── src/
│ ├── preprocess.py # Data cleaning, feature engineering, soup builder
│ ├── content_model.py # Phase 2: TF-IDF + cosine similarity
│ ├── embedding_model.py # Phase 3: Sentence transformer embeddings
│ ├── collab_model.py # Phase 4: SVD collaborative filtering
│ └── hybrid_model.py # Phase 5: Weighted hybrid + ablation study
├── evaluate.py # Phase 6: Precision@K, Recall@K, NDCG@K
├── app.py # Phase 7: Streamlit interactive demo
└── README.md

🚀 Quickstart
bash# 1. Install dependencies
pip install pandas numpy scikit-learn sentence-transformers scipy streamlit

# 2. Generate dataset

python data/generate_data.py

# 3. Generate embeddings (downloads ~80MB model on first run)

python src/embedding_model.py

# 4. Run evaluation

python evaluate.py

# 5. Launch interactive demo

streamlit run app.py

📊 Ablation Study — Alpha Sensitivity (NDCG@10)
Alpha NDCG@10 Signal
0.0 0.256 ← Pure collaborative filtering
0.3 0.276 ← CF dominant
0.5 0.319 ← Balanced
0.7 0.346 ← Best ✅ (content slightly dominant)
0.8 0.258 ← Content too dominant
1.0 0.064 ← Pure embeddings (stuck on same artist)
Key insight: purely content-based recommendations get trapped recommending
the same artist. Purely collaborative loses thematic relevance. The optimal
blend (α=0.7) achieves both diversity and relevance.

🛠️ Tech Stack
ComponentTechnologyData processingPython, Pandas, NumPyBaseline modelScikit-learn TF-IDFEmbedding modelHuggingFace sentence-transformersCollaborative filteringSciPy SVD (sparse matrix factorization)Hybrid fusionNumPy weighted averageEvaluationCustom Precision@K, Recall@K, NDCG@KWeb demoStreamlitVersion controlGit / GitHub

💡 Design Decisions
Why sentence transformers over TF-IDF?
TF-IDF treats "melancholic synth pop" and "sad electronic music" as 0% similar (no shared words). Sentence transformers understand they mean the same thing, scoring them ~91% similar. This is the difference between keyword matching and semantic understanding.
Why SVD for collaborative filtering?
A 200×500 user-item matrix is 93% sparse. SVD decompresses the hidden patterns — albums that attract similar listeners cluster together in 50-dimensional latent space, revealing non-obvious connections that content signals miss entirely.
Why a hybrid?
Content alone fails for genre-crossing discoveries. Collaborative alone fails for new albums (cold start). The hybrid handles both: content provides the signal when interaction data is sparse, collaborative adds behavioural diversity when it's available
