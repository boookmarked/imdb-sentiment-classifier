import html
import re
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="NeuroNLP | IMDB Sentiment Studio",
    page_icon="🎬",
    layout="centered",
)

# Midnight Slate (#0F172A) & Teal (#14B8A6)
WINE = "#0F172A"
WINE_CARD = "#1E293B"
WINE_BORDER = "#334155"
BLUE = "#14B8A6"
BLUE_HOVER = "#2DD4BF"
POS_BG = "rgba(20, 184, 166, 0.20)"
POS_BORDER = "#14B8A6"
NEG_BG = "rgba(244, 63, 94, 0.20)"
NEG_BORDER = "#F43F5E"
NEG_TEXT = "#FDA4AF"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600&display=swap');

.stApp {{
    background-color: {WINE};
    color: #F1F5F9;
    font-family: 'Inter', sans-serif;
}}
.block-container {{
    padding-top: 2.6rem;
    padding-bottom: 2.5rem;
    max-width: 780px;
}}
.hero-title {{
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2.6rem;
    font-weight: 700;
    color: {BLUE};
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.01em;
    line-height: 1.15;
}}
.hero-subtitle {{
    font-size: 1.02rem;
    color: #E2E8F0;
    opacity: 0.85;
    margin: 0 0 1.4rem 0;
    line-height: 1.5;
}}
.stat-strip {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin-bottom: 1.6rem;
}}
.stat-card {{
    background-color: {WINE_CARD};
    border: 1px solid {WINE_BORDER};
    border-radius: 10px;
    padding: 0.85rem 1rem;
    text-align: center;
}}
.stat-value {{
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: {BLUE};
}}
.stat-label {{
    font-size: 0.76rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    opacity: 0.9;
    margin-top: 0.15rem;
}}
.helper-note {{
    font-size: 0.88rem;
    color: {BLUE};
    opacity: 0.82;
    margin-bottom: 0.75rem;
}}
.result-card {{
    background-color: {WINE_CARD};
    border: 1px solid {WINE_BORDER};
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    margin-top: 1rem;
}}
.verdict-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.65rem;
}}
.verdict-label {{
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 1.45rem;
    font-weight: 700;
}}
.verdict-score {{
    font-size: 0.92rem;
    font-weight: 600;
    opacity: 0.9;
}}
.meter-track {{
    display: flex;
    height: 10px;
    width: 100%;
    border-radius: 999px;
    overflow: hidden;
    background-color: #0B1220;
    border: 1px solid {WINE_BORDER};
}}
.meter-neg {{
    background-color: {NEG_BORDER};
    height: 100%;
}}
.meter-pos {{
    background-color: {BLUE};
    height: 100%;
}}
.meter-labels {{
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    margin-top: 0.4rem;
    opacity: 0.85;
}}
.highlight-box {{
    background-color: #0B1220;
    border: 1px solid {WINE_BORDER};
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    margin-top: 0.85rem;
    line-height: 1.9;
    font-size: 0.95rem;
}}
.tok-pos {{
    background-color: {POS_BG};
    border-bottom: 2px solid {POS_BORDER};
    color: {BLUE};
    padding: 1px 4px;
    border-radius: 4px;
}}
.tok-neg {{
    background-color: {NEG_BG};
    border-bottom: 2px solid {NEG_BORDER};
    color: {NEG_TEXT};
    padding: 1px 4px;
    border-radius: 4px;
}}
.history-item {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background-color: {WINE_CARD};
    border: 1px solid {WINE_BORDER};
    border-radius: 8px;
    padding: 0.55rem 0.9rem;
    margin-bottom: 0.45rem;
    font-size: 0.86rem;
}}
.history-text {{
    color: {BLUE};
    opacity: 0.9;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 72%;
}}
div.stButton > button[kind="primary"] {{
    background-color: {BLUE};
    color: {WINE};
    border: none;
    font-weight: 600;
    border-radius: 8px;
}}
div.stButton > button[kind="primary"]:hover {{
    background-color: {BLUE_HOVER};
    color: {WINE};
}}
div.stButton > button[kind="secondary"] {{
    background-color: {WINE_CARD};
    color: {BLUE};
    border: 1px solid {WINE_BORDER};
    border-radius: 8px;
}}
div.stButton > button[kind="secondary"]:hover {{
    border-color: {BLUE};
    color: {BLUE_HOVER};
}}
div.stDownloadButton > button {{
    background-color: {BLUE};
    color: {WINE};
    border: none;
    font-weight: 600;
    border-radius: 8px;
}}
a {{
    color: {BLUE};
}}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("sentiment_pipeline.joblib")
@st.cache_resource
def load_transformer():
    from transformers import pipeline as hf_pipeline
    return hf_pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
    )

def get_verdict(pos_prob):
    if pos_prob >= 0.78:
        return "Strong Positive"
    if pos_prob >= 0.55:
        return "Leaning Positive"
    if pos_prob > 0.45:
        return "Uncertain"
    if pos_prob > 0.22:
        return "Leaning Negative"
    return "Strong Negative"

def highlight_review(text, pipeline):
    vec = pipeline.named_steps["tfidfvectorizer"]
    clf = pipeline.named_steps["logisticregression"]
    vocab = vec.vocabulary_
    coefs = clf.coef_[0]

    tokens = re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
    rendered = []
    for tok in tokens:
        if tok.isalpha():
            w = tok.lower()
            idx = vocab.get(w)
            safe_tok = html.escape(tok)
            if idx is not None:
                weight = coefs[idx]
                if weight >= 1.2:
                    rendered.append(f'<span class="tok-pos" title="Positive weight: +{weight:.2f}">{safe_tok}</span>')
                elif weight <= -1.2:
                    rendered.append(f'<span class="tok-neg" title="Negative weight: {weight:.2f}">{safe_tok}</span>')
                else:
                    rendered.append(safe_tok)
            else:
                rendered.append(safe_tok)
        else:
            rendered.append(html.escape(tok))
    return "".join(rendered)

# --- Hero Header ---
st.markdown('<div class="hero-title">IMDB Sentiment Studio</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">'
    'Paste any movie review or upload a CSV to predict whether it reads Positive or Negative, '
    'see how confident the model is, and inspect which words drove the call.'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown("""
<div class="stat-strip">
  <div class="stat-card">
    <div class="stat-value">50,000</div>
    <div class="stat-label">IMDB Reviews</div>
  </div>
  <div class="stat-card">
    <div class="stat-value">90.75%</div>
    <div class="stat-label">Test Accuracy</div>
  </div>
  <div class="stat-card">
    <div class="stat-value">TF-IDF + LogReg</div>
    <div class="stat-label">Model Pipeline</div>
  </div>
</div>
""", unsafe_allow_html=True)

try:
    pipeline = load_model()
except FileNotFoundError:
    st.error("Model file `sentiment_pipeline.joblib` was not found in this folder.")
    st.stop()

TRICKY_REVIEWS = [
    "An absolute masterpiece! Deeply moving performances and a great soundtrack.",
    "A sharp, heartfelt film with memorable characters and brilliant direction.",
    "The visuals were breathtaking, but the story was painfully dull and predictable.",
    "The acting was decent, not bad at all.",
]

if "history" not in st.session_state:
    st.session_state.history = []
if "tricky_idx" not in st.session_state:
    st.session_state.tricky_idx = 0
if "review_input" not in st.session_state:
    st.session_state.review_input = ""

tab1, tab2, tab3 = st.tabs(["Single Review", "Batch CSV Upload", "Compare Models"])

# --- Tab 1: Single Review ---
with tab1:
    st.markdown(
        '<div class="helper-note">'
        'Write at least 3 words to get a prediction, or click <b>Try an example</b> below the box.'
        '</div>',
        unsafe_allow_html=True,
    )

    def load_example():
        st.session_state.review_input = TRICKY_REVIEWS[st.session_state.tricky_idx % len(TRICKY_REVIEWS)]
        st.session_state.tricky_idx += 1

    review = st.text_area(
        "Enter a review to analyze:",
        key="review_input",
        height=140,
        placeholder="Example: A sharp, heartfelt film with memorable performances and great pacing.",
    )

    btn_a, btn_b, _ = st.columns([1.2, 1.4, 2.4])
    with btn_a:
        analyze_clicked = st.button("Analyze", type="primary", use_container_width=True)
    with btn_b:
        st.button("Try an example", on_click=load_example, use_container_width=True)

    if analyze_clicked:
        cleaned = review.strip()
        if len(cleaned.split()) < 3:
            st.warning("Please enter at least 3 words so the model has enough context.")
        else:
            probs = pipeline.predict_proba([cleaned])[0]
            neg_pct = float(probs[0]) * 100
            pos_pct = float(probs[1]) * 100
            verdict = get_verdict(float(probs[1]))
            verdict_color = BLUE if pos_pct >= 50 else NEG_TEXT

            st.markdown(f"""
            <div class="result-card">
              <div class="verdict-row">
                <div class="verdict-label" style="color: {verdict_color};">{verdict}</div>
                <div class="verdict-score">{max(pos_pct, neg_pct):.1f}% score</div>
              </div>
              <div class="meter-track">
                <div class="meter-neg" style="width: {neg_pct:.1f}%;"></div>
                <div class="meter-pos" style="width: {pos_pct:.1f}%;"></div>
              </div>
              <div class="meter-labels">
                <span style="color: {NEG_TEXT};">Negative {neg_pct:.1f}%</span>
                <span style="color: {BLUE};">Positive {pos_pct:.1f}%</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(
                f'<div class="highlight-box">{highlight_review(cleaned, pipeline)}</div>',
                unsafe_allow_html=True,
            )
            st.caption("Highlighted words show strong learned weights: teal leans Positive, soft rose leans Negative.")

            st.session_state.history.insert(0, {
                "text": cleaned,
                "verdict": verdict,
                "score": f"{max(pos_pct, neg_pct):.1f}%",
                "positive": pos_pct >= 50,
            })
            st.session_state.history = st.session_state.history[:5]

    if st.session_state.history:
        st.markdown("#### Recent Analyses")
        for item in st.session_state.history:
            color = BLUE if item["positive"] else NEG_TEXT
            safe_txt = html.escape(item["text"])
            st.markdown(
                f'<div class="history-item">'
                f'<span class="history-text">{safe_txt}</span>'
                f'<span style="color:{color}; font-weight:600;">{item["verdict"]} ({item["score"]})</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

# --- Tab 2: Batch CSV Upload ---
with tab2:
    st.markdown(
        '<div class="helper-note">'
        'Upload any <code>.csv</code> file with a text column to analyze all rows at once. '
        'Need a file to try? Download '
        '<a href="https://github.com/boookmarked/imdb-sentiment-classifier/blob/main/sample_reviews.csv" target="_blank">sample_reviews.csv</a> '
        'from GitHub.'
        '</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Upload a CSV file of reviews", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except pd.errors.EmptyDataError:
            st.error("That CSV file is empty. Please upload a file with data.")
            st.stop()
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()

        if df.empty or len(df.columns) == 0:
            st.error("The uploaded CSV has no rows or columns.")
            st.stop()

        text_col = st.selectbox("Select the column containing reviews:", df.columns)

        if st.button("Analyze CSV", type="primary"):
            valid_df = df.copy()
            valid_df[text_col] = valid_df[text_col].fillna("").astype(str).str.strip()
            blanks = (valid_df[text_col] == "").sum()

            if blanks == len(valid_df):
                st.warning("The selected column only has blank rows.")
                st.stop()
            if blanks > 0:
                st.warning(f"Skipped {blanks} blank row(s).")
                valid_df = valid_df[valid_df[text_col] != ""].reset_index(drop=True)

            preds = pipeline.predict(valid_df[text_col])
            probs = pipeline.predict_proba(valid_df[text_col])

            valid_df["Sentiment"] = ["Positive" if p == 1 else "Negative" for p in preds]
            valid_df["Confidence (%)"] = [round(probs[i][p] * 100, 1) for i, p in enumerate(preds)]

            st.session_state["batch_results"] = valid_df

        if "batch_results" in st.session_state:
            res_df = st.session_state["batch_results"]
            total = len(res_df)
            pos_count = int((res_df["Sentiment"] == "Positive").sum())
            neg_count = int((res_df["Sentiment"] == "Negative").sum())
            avg_conf = float(res_df["Confidence (%)"].mean())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total", f"{total}")
            k2.metric("Positive", f"{pos_count} ({pos_count/total*100:.0f}%)")
            k3.metric("Negative", f"{neg_count} ({neg_count/total*100:.0f}%)")
            k4.metric("Avg Score", f"{avg_conf:.1f}%")

            filt = st.radio("Filter rows:", ["All", "Positive", "Negative"], horizontal=True)
            display_df = res_df if filt == "All" else res_df[res_df["Sentiment"] == filt]
            st.dataframe(display_df, use_container_width=True)

            counts = res_df["Sentiment"].value_counts().reindex(["Positive", "Negative"], fill_value=0)
            fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
            fig.patch.set_facecolor(WINE_CARD)
            ax.set_facecolor(WINE_CARD)
            bars = ax.bar(counts.index, counts.values, color=[BLUE, NEG_BORDER], width=0.45)
            ax.set_title("Sentiment Distribution", color=BLUE, fontsize=12, fontweight="bold", pad=10)
            ax.set_ylabel("Reviews", color=BLUE)
            ax.tick_params(colors=BLUE)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            for spine in ["left", "bottom"]:
                ax.spines[spine].set_color(WINE_BORDER)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{int(h)}", ha="center", va="bottom", color=BLUE, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)

            csv_data = res_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download results",
                data=csv_data,
                file_name="sentiment_results.csv",
                mime="text/csv",
            )
# --- Tab 3: Compare Models ---
with tab3:
    st.markdown(
        '<div class="helper-note">'
        'Compare your Week 2 classical model (<b>TF-IDF + LogReg</b>) side-by-side against '
        'a pre-trained Hugging Face transformer (<b>DistilBERT</b>). '
        'Long reviews are safely truncated at 512 tokens.'
        '</div>',
        unsafe_allow_html=True,
    )

    cmp_text = st.text_area(
        "Enter a review to compare both models:",
        height=130,
        key="cmp_input",
        placeholder="Try: The acting was decent, not bad at all.",
    )

    if st.button("Compare Models", type="primary"):
        cleaned_cmp = cmp_text.strip()
        if len(cleaned_cmp.split()) < 3:
            st.warning("Please enter at least 3 words to compare both models.")
        else:
            c1, c2 = st.columns(2)

            with c1:
                probs = pipeline.predict_proba([cleaned_cmp])[0]
                pos_pct = float(probs[1]) * 100
                neg_pct = float(probs[0]) * 100
                verdict = "Positive" if pos_pct >= 50 else "Negative"
                st.markdown("#### TF-IDF + LogReg")
                st.caption("Week 2 | 91.33% acc | 0.45 ms/review")
                if verdict == "Positive":
                    st.success(f"{verdict} ({pos_pct:.1f}%)")
                else:
                    st.error(f"{verdict} ({neg_pct:.1f}%)")

            with c2:
                st.markdown("#### DistilBERT")
                st.caption("Hugging Face SST-2 | 85.67% acc | 863.8 ms/review")
                with st.spinner("Running DistilBERT..."):
                    hf_model = load_transformer()
                    hf_res = hf_model(cleaned_cmp, truncation=True, max_length=512)[0]
                label = "Positive" if hf_res["label"] == "POSITIVE" else "Negative"
                score = hf_res["score"] * 100
                if label == "Positive":
                    st.success(f"{label} ({score:.1f}%)")
                else:
                    st.error(f"{label} ({score:.1f}%)")            

with st.expander("About this model"):
    st.markdown(
        "- **Training data:** 50,000 balanced IMDB movie reviews (25,000 positive, 25,000 negative).\n"
        "- **Pipeline:** `TfidfVectorizer(max_features=50000, ngram_range=(1, 2))` + `LogisticRegression(max_iter=1000)`.\n"
        "- **Held-out test accuracy:** **90.75%** (0.91 F1 score on both classes).\n"
        "- **Known limits:** Linear models rely on weighted word and word-pair counts, so sarcasm, mixed opinions, and strong negation (like *\"not bad at all\"*) can still mislead them.\n"
        "- **Source code:** [github.com/boookmarked/imdb-sentiment-classifier](https://github.com/boookmarked/imdb-sentiment-classifier)"
    )
