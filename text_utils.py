"""Text cleaning shared by train.py, the notebook and the Streamlit app.

Keeping this in one file matters: the app has to clean new reviews in exactly
the same way the training data was cleaned, otherwise the saved vectorizer
sees words it was never trained on.
"""
import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Negation words flip the meaning of a review ("not good"), so they are kept
# even though they appear in standard stop word lists.
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "neither",
             "cannot", "nobody", "without"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS

CONTRACTIONS = {"can't": "cannot", "won't": "will not", "shan't": "shall not",
                "ain't": "is not"}

_stemmer = PorterStemmer()
_html = re.compile(r"<[^>]+>")
_url = re.compile(r"https?://\S+|www\.\S+")
_not = re.compile(r"n't\b")
_letters = re.compile(r"[a-z]+")


def clean_text(text) -> str:
    """Lowercase, strip HTML/URLs, expand contractions, keep letters only,
    drop stop words (except negations) and stem what is left."""
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("\u2019", "'")
    text = _html.sub(" ", text)
    text = _url.sub(" ", text)
    for short, full in CONTRACTIONS.items():
        text = text.replace(short, full)
    text = _not.sub(" not", text)
    tokens = _letters.findall(text)
    tokens = [t for t in tokens if len(t) > 1 and t not in STOP_WORDS]
    return " ".join(_stemmer.stem(t) for t in tokens)


def rating_to_sentiment(rating: int) -> str:
    """1-2 stars -> Negative, 3 -> Neutral, 4-5 -> Positive."""
    if rating <= 2:
        return "Negative"
    if rating == 3:
        return "Neutral"
    return "Positive"
