# IMDB Sentiment Studio

An end-to-end NLP sentiment analysis project and live Streamlit web app built on the **IMDB Dataset of 50K Movie Reviews**, comparing a custom-trained `scikit-learn` pipeline against a pre-trained Hugging Face Transformer (`DistilBERT`).

**Live App:** https://neuronlp-apoorvi.streamlit.app/

## Dataset
- **Source:** [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Size:** 50,000 balanced reviews (25,000 positive, 25,000 negative)
- **Sample Test Files:** `sample_reviews.csv` (20 reviews) and `sentiment_results.csv`

## Project Progression

### Week 1: Baseline Classifier
1. Exploratory data analysis (class balance and review length histogram)
2. Text cleaning (lowercasing, removing HTML `<br />` tags and punctuation)
3. Train/test split (`80/20`, `random_state=42`)
4. `CountVectorizer(max_features=10000)` fitted on training data only
5. `LogisticRegression(max_iter=1000)` achieving **87.58% test accuracy**

### Week 2: Better Features and Honest Evaluation
Compared three `scikit-learn` pipelines using TF-IDF on the exact same 80/20 split:

| Model | Accuracy | F1 Score |
|---|---|---|
| TF-IDF (1-2 words) + Logistic Regression | **90.75%** | **0.9091** |
| TF-IDF (1-word) + Logistic Regression | 89.92% | 0.9012 |
| TF-IDF (1-2 words) + MultinomialNB | 88.42% | 0.8853 |

- **Precision and Recall:** For this model, **precision** measures how often a review predicted as Positive (or Negative) actually belongs to that class (0.90 Positive / 0.92 Negative), while **recall** measures how many of the truly Positive (or Negative) reviews the model successfully caught (0.92 Positive / 0.90 Negative). Both classes reach a balanced **0.91 F1 score**.
- **Error Analysis:** Most misclassified reviews contain mixed opinions or negative-sounding plot words (e.g., horror reviews) despite an overall positive rating.
- Saved and reloaded the winning pipeline as `sentiment_pipeline.joblib`.

### Week 3: Interactive Streamlit Web App
Built and deployed **IMDB Sentiment Studio** (`app.py`) with a Midnight Slate and Teal dark theme:
- **Context Header:** Displays dataset size (50,000 reviews), test accuracy (90.75%), and pipeline overview right up front.
- **Single Review Mode:** Verdict card (`Strong Positive` / `Leaning Positive` / `Uncertain` / `Leaning Negative` / `Strong Negative`), split probability meter, inline word highlighting, one-click `Try an example` button, and a `Recent Analyses` history strip.
- **Batch CSV Upload Mode:** Upload any `.csv` file, pick the text column, inspect a 4-KPI summary strip (`Total`, `Positive`, `Negative`, `Avg Score`), filter rows, view the themed distribution chart, and download `sentiment_results.csv` (20/20 accurate on `sample_reviews.csv`).
- **Model Caching & Validation:** Uses `@st.cache_resource` so models load only once, and handles empty text, blank rows, or invalid/empty CSV uploads gracefully.

### Week 4: Capstone Comparison with a Pre-trained Transformer
Added a **Compare Models** tab running both `TF-IDF + Logistic Regression` and `distilbert-base-uncased-finetuned-sst-2-english` (Hugging Face) side-by-side with `truncation=True` and `@st.cache_resource`.

Benchmark on the exact same **300 IMDB test reviews** (CPU):

| Model | Accuracy (%) | Total Time (s) | Avg Time / Review (ms) |
|---|---|---|---|
| TF-IDF (1-2 words) + Logistic Regression | **91.33%** | **0.134 s** | **0.45 ms** |
| DistilBERT (Hugging Face SST-2) | 85.67% | 259.148 s | 863.83 ms |

- **Accuracy vs. Speed Trade-off:** On the 300-review IMDB test sample, TF-IDF + Logistic Regression outperformed the pre-trained DistilBERT model on both accuracy (**91.33%** vs **85.67%**) and speed (**0.45 ms** vs **863.83 ms** per review, nearly 2,000x faster on CPU). This happens because the classical model was trained directly on 50,000 long IMDB reviews, whereas `distilbert-base-uncased-finetuned-sst-2-english` was fine-tuned on short SST-2 snippets and truncates long reviews at 512 tokens. However, DistilBERT still shines on short negation phrases like `"The acting was decent, not bad at all."` (`Positive 99.9%` vs TF-IDF's `Negative 96.4%`).

## Run Locally
```bash
git clone https://github.com/boookmarked/imdb-sentiment-classifier.git
cd imdb-sentiment-classifier
pip install -r requirements.txt
streamlit run app.py
```

## Ideas for Next Steps
- Fine-tune DistilBERT directly on the IMDB training set to combine contextual understanding with domain accuracy.
- Add a "Find similar reviews" tab using `sentence-transformers` embeddings and cosine similarity.
- Support multi-class sentiment (e.g., 1 to 5 star ratings) instead of binary Positive/Negative.

## Internship

This project was built during the remote [machine learning internship](https://www.skill-me-intern.in/internships/machine-learning?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe machine learning internship](https://img.shields.io/static/v1?label=SkillMe&message=machine%20learning%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=4735)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=4735
