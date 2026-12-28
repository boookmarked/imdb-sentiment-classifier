import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import joblib

@st.cache_resource
def load_model():
    return joblib.load("sentiment_pipeline.joblib")

st.title("IMDB Sentiment Analyzer")
st.markdown("""
<style>
div.stButton > button[kind="primary"] {
    background-color: #9DB3D3;
    color: #3F1521;
    border: none;
    font-weight: 600;
}
div.stButton > button[kind="primary"]:hover {
    background-color: #B4C6E0;
    color: #3F1521;
}
</style>
""", unsafe_allow_html=True)
pipeline = load_model()
tab1, tab2 = st.tabs(["Single Review", "Batch CSV Upload"])

with tab1:
    review = st.text_area("Enter a review to analyze:", height=150)

    if st.button("Analyze", type="primary"):
        if len(review.strip().split()) < 3:
            st.warning("Please enter at least 3 words.")
        else:
            pred = pipeline.predict([review])[0]
            probs = pipeline.predict_proba([review])[0]
            confidence = probs[pred] * 100

            if pred == 1:
                st.success(f"Positive ({confidence:.1f}% confidence)")
            else:
                st.error(f"Negative ({confidence:.1f}% confidence)")
with tab2:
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

            st.dataframe(valid_df, use_container_width=True)

            # Bar chart of Positive vs Negative
            counts = valid_df["Sentiment"].value_counts().reindex(["Positive", "Negative"], fill_value=0)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.bar(counts.index, counts.values, color=["#10B981", "#EF4444"], width=0.5)
            ax.set_title("Sentiment Distribution")
            ax.set_ylabel("Number of Reviews")
            st.pyplot(fig)

            # Download button
            csv_data = valid_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download results",
                data=csv_data,
                file_name="sentiment_results.csv",
                mime="text/csv",
            )                