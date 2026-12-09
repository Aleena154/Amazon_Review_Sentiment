"""Streamlit app: predict whether an Amazon device review is Negative, Neutral or Positive."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from text_utils import clean_text

MODELS = Path(__file__).parent / "models"
COLORS = {"Negative": "#E45756", "Neutral": "#F2B134", "Positive": "#54A24B"}
EMOJI = {"Negative": "👎", "Neutral": "😐", "Positive": "👍"}
EXAMPLES = {
    "Positive": "Bought this for my daughter and she loves it. Battery lasts all day and the screen is great for the price.",
    "Neutral": "It's okay. Does what it says, but nothing special and the speaker is a bit quiet.",
    "Negative": "Stopped charging after two weeks. Terrible quality, I want to return it.",
}

st.set_page_config(page_title="Review Sentiment Classifier", page_icon="💬", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS / "model.pkl")
    vectorizer = joblib.load(MODELS / "vectorizer.pkl")
    meta = json.loads((MODELS / "labels.json").read_text())
    return model, vectorizer, meta


model, vectorizer, meta = load_artifacts()

st.title("💬 Review Sentiment Classifier")
st.write("Paste a product review and the model will say whether it reads as "
         "**Negative**, **Neutral** or **Positive**.")

if "review" not in st.session_state:
    st.session_state["review"] = ""

st.caption("Try an example:")
cols = st.columns(3)
for col, (label, text) in zip(cols, EXAMPLES.items()):
    if col.button(f"{EMOJI[label]} {label} review", width="stretch"):
        st.session_state["review"] = text

review = st.text_area("Review text", key="review", height=150,
                      placeholder="Type or paste a review here...")

if st.button("Predict sentiment", type="primary"):
    cleaned = clean_text(review)
    if not review.strip():
        st.warning("Please enter a review first.")
    elif not cleaned:
        st.warning("That text has no usable words after cleaning. Try a longer, written review.")
    else:
        X = vectorizer.transform([cleaned])
        probs = model.predict_proba(X)[0]
        classes = list(model.classes_)
        best = classes[int(probs.argmax())]
        st.markdown(
            f"<div style='padding:1rem;border-radius:8px;background:{COLORS[best]}22;"
            f"border-left:6px solid {COLORS[best]}'><span style='font-size:1.4rem'>"
            f"{EMOJI[best]} Predicted class: <b>{best}</b></span><br>"
            f"Confidence: <b>{probs.max():.1%}</b></div>", unsafe_allow_html=True)
        if X.nnz == 0:
            st.info("None of these words were in the training vocabulary, so this prediction is mostly a guess.")
        elif probs.max() < 0.5:
            st.info("The model is not very sure about this one.")
        st.subheader("Probability for each class")
        prob_df = pd.DataFrame({"Class": classes, "Probability": probs}).set_index("Class").loc[
            ["Negative", "Neutral", "Positive"]]
        st.bar_chart(prob_df, color="#4C78A8")
        st.dataframe(prob_df.style.format("{:.1%}"), width="stretch")
        with st.expander("What the model actually saw (cleaned text)"):
            st.code(cleaned)

with st.expander("About this model"):
    st.markdown(
        f"- **Model:** {meta['model']} on TF-IDF features (unigrams and bigrams)\n"
        "- **Trained on:** about 4,400 unique Amazon device reviews (Kindle, Fire tablets, Echo) "
        "from the Datafiniti dataset on Kaggle\n"
        "- **Classes:** 1-2 stars = Negative, 3 stars = Neutral, 4-5 stars = Positive\n"
        "- **Known weakness:** only about 4% of the training reviews were Neutral and 2% Negative, so the model "
        "is much better at spotting Positive reviews. Neutral is the hardest class.")
