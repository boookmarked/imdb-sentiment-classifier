# IMDB Sentiment Classifier

An end-to-end NLP sentiment analysis project and live Streamlit web app built on the **IMDB Dataset of 50K Movie Reviews**.

**Live App:** https://imdb-sentiment-classifier-3b4c7ukt64hmzane2wlncg.streamlit.app/

## Dataset
- **Source:** [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Size:** 50,000 balanced reviews (25,000 positive, 25,000 negative)
- **Sample Test File:** `sample_reviews.csv` (20 reviews) and `sentiment_results.csv`

## Week 1: Baseline Classifier
1. Exploratory data analysis (class balance and review length histogram)
2. Text cleaning (lowercasing, removing HTML `<br />` tags and punctuation)
3. Train/test split (`80/20`, `random_state=42`)
4. `CountVectorizer(max_features=10000)` fitted on training data only
5. `LogisticRegression(max_iter=1000)` achieving **87.58% test accuracy**

## Week 2: Better Features and Honest Evaluation
Compared three `scikit-learn` pipelines using TF-IDF on the exact same 80/20 split:

| Model | Accuracy | F1 Score |
|---|---|---|
| TF-IDF (1-2 words) + Logistic Regression | **90.75%** | **0.9091** |
| TF-IDF (1-word) + Logistic Regression | 89.92% | 0.9012 |
| TF-IDF (1-2 words) + MultinomialNB | 88.42% | 0.8853 |

- **Precision and Recall:** For this model, **precision** measures how often a review predicted as Positive (or Negative) actually belongs to that class (0.90 Positive / 0.92 Negative), while **recall** measures how many of the truly Positive (or Negative) reviews the model successfully caught (0.92 Positive / 0.90 Negative). Both classes reach a balanced **0.91 F1 score**.
- **Error Analysis:** Most misclassified reviews contain mixed opinions or negative-sounding plot words (e.g., horror reviews) despite an overall positive rating. Strong negation like `"not a bad movie"` can still trip up the linear model because `"bad"` carries the strongest negative weight.
- Saved and reloaded the winning pipeline as `sentiment_pipeline.joblib`.

## Week 3: Streamlit Web App
Built and deployed an interactive web app (`app.py`) powered by `sentiment_pipeline.joblib`:
- **Single Review mode:** Enter any review to get a Positive/Negative prediction with a confidence score (`predict_proba`) and validation for empty or short inputs.
- **Batch CSV Upload mode:** Upload a CSV, pick the text column, view predictions in a table and sentiment distribution bar chart, and download the results as a CSV.
- **Model caching & error handling:** Uses `@st.cache_resource` so the model loads only once, and handles blank rows or invalid/empty CSV uploads gracefully.
- Achieved **20/20** accurate predictions on `sample_reviews.csv` (10 Positive, 10 Negative).

### Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Internship

This project was built during the remote [machine learning internship](https://www.skill-me-intern.in/internships/machine-learning?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe machine learning internship](https://img.shields.io/static/v1?label=SkillMe&message=machine%20learning%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=4735)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=4735
