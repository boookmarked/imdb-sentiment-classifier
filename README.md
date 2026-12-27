# IMDB Sentiment Classifier (SkillMe ML Internship - Week 1)

A beginner-friendly sentiment analysis model built with Python and `scikit-learn` on the **IMDB Dataset of 50K Movie Reviews**.

## Dataset
- **Source:** [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- **Size:** 50,000 balanced reviews (25,000 positive, 25,000 negative)

## Method
1. Exploratory data analysis (class balance & review length histogram)
2. Text cleaning (lowercasing, removing HTML `<br />` tags and punctuation)
3. Train/test split (`80/20`, `random_state=42`)
4. Feature extraction with `CountVectorizer(max_features=10000)` fitted on training data only
5. Classification using `LogisticRegression(max_iter=1000)`

## Results
- **Test Accuracy:** **87.58%** (exceeds the 85% benchmark)
- **Observation:** Misclassified `"The acting was decent, not bad at all."` as Negative because bag-of-words ignores word order and negation - something to improve in Week 2 with n-grams and TF-IDF.

## Notebook
- `Week1_Sentiment_Classifier.ipynb` (includes an "Open in Colab" badge)

## Internship

This project was built during the remote [machine learning internship](https://www.skill-me-intern.in/internships/machine-learning?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe machine learning internship](https://img.shields.io/static/v1?label=SkillMe&message=machine%20learning%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=4735)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=4735
