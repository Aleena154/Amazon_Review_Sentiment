"""Train and evaluate the review sentiment classifier.

Run:  python train.py --csv path/to/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv

Outputs (relative to this folder):
  data/reviews_clean.csv     slim copy of the dataset used for training
  models/model.pkl           best classifier
  models/vectorizer.pkl      fitted TF-IDF vectorizer
  models/labels.json         class order used by the model
  results/                   metrics tables, reports and charts
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from text_utils import clean_text, rating_to_sentiment

SEED = 42
LABELS = ["Negative", "Neutral", "Positive"]
TEXT_COL, RATING_COL = "reviews.text", "reviews.rating"
ROOT = Path(__file__).parent
(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)


def load_and_prepare(csv_path):
    cols = [TEXT_COL, "reviews.title", RATING_COL, "name"]
    raw = pd.read_csv(csv_path, usecols=cols)
    report = {
        "rows_raw": int(len(raw)),
        "columns_in_file": 24,
        "missing_text": int(raw[TEXT_COL].isna().sum()),
        "missing_rating": int(raw[RATING_COL].isna().sum()),
        "missing_title": int(raw["reviews.title"].isna().sum()),
        "duplicate_rows_on_used_columns": int(raw.duplicated().sum()),
        "duplicate_review_texts": int(raw[TEXT_COL].duplicated().sum()),
        "rating_counts_raw": {int(k): int(v) for k, v in
                              raw[RATING_COL].value_counts().sort_index().items()},
    }
    df = raw.dropna(subset=[TEXT_COL, RATING_COL]).copy()
    df = df.drop_duplicates(subset=TEXT_COL, keep="first")  # same text in train and test would inflate scores
    df["sentiment"] = df[RATING_COL].astype(int).map(rating_to_sentiment)
    df["clean_text"] = df[TEXT_COL].map(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    report["rows_after_cleaning"] = int(len(df))
    report["class_counts"] = df["sentiment"].value_counts().reindex(LABELS).astype(int).to_dict()
    return raw, df, report


def make_candidates():
    tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)
    return {
        "Multinomial Naive Bayes": (
            Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB())]),
            {"clf__alpha": [0.1, 0.3, 0.5, 1.0], "clf__fit_prior": [True, False]}),
        "Logistic Regression": (
            Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=SEED))]),
            {"clf__C": [0.1, 1, 10, 100]}),
        "Linear SVM": (
            Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(
                class_weight="balanced", random_state=SEED))]),
            {"clf__C": [0.01, 0.1, 1, 10]}),
        "Decision Tree": (
            Pipeline([("tfidf", tfidf()), ("clf", DecisionTreeClassifier(
                class_weight="balanced", random_state=SEED))]),
            {"clf__max_depth": [None, 10, 20], "clf__min_samples_leaf": [1, 2, 5]}),
    }


def plot_cm(cm, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    for ax, data, fmt, sub in [(axes[0], cm, "d", "Counts"), (axes[1], cm_norm, ".2f", "Row-normalised (recall)")]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", cbar=False,
                    xticklabels=LABELS, yticklabels=LABELS, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(sub)
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(csv_path):
    raw, df, report = load_and_prepare(csv_path)
    print(json.dumps(report, indent=2))

    # ---- charts about the data ------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    raw[RATING_COL].value_counts().sort_index().plot.bar(ax=ax[0], color="#4C78A8", rot=0)
    ax[0].set_title("Star ratings (raw file, 5,000 rows)"); ax[0].set_xlabel("Rating"); ax[0].set_ylabel("Reviews")
    counts = df["sentiment"].value_counts().reindex(LABELS)
    counts.plot.bar(ax=ax[1], color=["#E45756", "#F2B134", "#54A24B"], rot=0)
    for i, v in enumerate(counts):
        ax[1].text(i, v, str(v), ha="center", va="bottom")
    ax[1].set_title("Sentiment classes (after removing duplicates)"); ax[1].set_xlabel(""); ax[1].set_ylabel("Reviews")
    fig.tight_layout(); fig.savefig(ROOT / "results/class_distribution.png", dpi=150); plt.close(fig)

    # ---- split ------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["sentiment"], test_size=0.2, stratify=df["sentiment"], random_state=SEED)
    print("train", len(X_train), "test", len(X_test))
    print(y_test.value_counts().reindex(LABELS).to_dict())
    report["train_size"], report["test_size"] = int(len(X_train)), int(len(X_test))
    report["test_class_counts"] = y_test.value_counts().reindex(LABELS).astype(int).to_dict()

    # ---- train + tune -----------------------------------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted, reports = [], {}, {}
    for name, (pipe, grid) in make_candidates().items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        pred = best.predict(X_test)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
        rows.append({
            "Model": name,
            "Best parameters": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
            "CV macro-F1 (train)": round(gs.best_score_, 4),
            "Test accuracy": round(accuracy_score(y_test, pred), 4),
            "Test macro precision": round(p, 4),
            "Test macro recall": round(r, 4),
            "Test macro F1": round(f, 4),
            "Test weighted F1": round(f1_score(y_test, pred, average="weighted"), 4),
        })
        fitted[name] = best
        reports[name] = classification_report(y_test, pred, labels=LABELS, digits=3, zero_division=0)
        plot_cm(confusion_matrix(y_test, pred, labels=LABELS), name,
                ROOT / f"results/confusion_matrix_{name.lower().replace(' ', '_')}.png")
        print(f"\n== {name} ==  best={gs.best_params_}  cv_f1={gs.best_score_:.4f}")
        print(reports[name])

    results = pd.DataFrame(rows)
    # Model choice uses cross-validated macro-F1 on the training split only,
    # so the test set stays an untouched final check.
    best_name = results.sort_values(["CV macro-F1 (train)", "Test macro F1"], ascending=False).iloc[0]["Model"]
    results["Selected"] = results["Model"].eq(best_name)
    results.to_csv(ROOT / "results/model_comparison.csv", index=False)
    (ROOT / "results/classification_reports.txt").write_text(
        "\n\n".join(f"=== {n} ===\n{t}" for n, t in reports.items()))
    print("\n", results.drop(columns=["Best parameters"]).to_string(index=False))
    print("\nSelected model:", best_name)

    # comparison chart
    fig, ax = plt.subplots(figsize=(9, 4))
    plot_df = results.set_index("Model")[["Test accuracy", "Test macro precision", "Test macro recall", "Test macro F1"]]
    plot_df.plot.bar(ax=ax, rot=15, colormap="viridis")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.set_title("Model comparison on the held-out test set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "results/model_comparison.png", dpi=150); plt.close(fig)

    # ---- bootstrap CI for chosen model -----------------------------------
    best_pipe = fitted[best_name]
    pred = np.asarray(best_pipe.predict(X_test)); truth = y_test.to_numpy()
    rng = np.random.default_rng(SEED)
    boots = [f1_score(truth[i], pred[i], average="macro", zero_division=0)
             for i in (rng.integers(0, len(truth), len(truth)) for _ in range(1000))]
    report["selected_model"] = best_name
    report["selected_macro_f1_95ci"] = [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]

    # ---- save the artifacts (model and vectorizer kept separate) ---------
    vectorizer, model = best_pipe.named_steps["tfidf"], best_pipe.named_steps["clf"]
    joblib.dump(vectorizer, ROOT / "models/vectorizer.pkl")
    joblib.dump(model, ROOT / "models/model.pkl")
    (ROOT / "models/labels.json").write_text(json.dumps({
        "classes": [str(c) for c in model.classes_], "model": best_name,
        "has_predict_proba": hasattr(model, "predict_proba")}))
    report["model_has_predict_proba"] = bool(hasattr(model, "predict_proba"))
    (ROOT / "results/dataset_report.json").write_text(json.dumps(report, indent=2))
    df[[TEXT_COL, "reviews.title", RATING_COL, "name", "sentiment"]].to_csv(ROOT / "data/reviews_clean.csv", index=False)

    # top words for the selected model if it is linear
    if hasattr(model, "coef_"):
        names = np.array(vectorizer.get_feature_names_out())
        lines = []
        for i, c in enumerate(model.classes_):
            top = names[np.argsort(model.coef_[i])[-12:][::-1]]
            lines.append(f"{c}: " + ", ".join(top))
        (ROOT / "results/top_words_per_class.txt").write_text("\n".join(lines))
        print("\n".join(lines))
    print("\nCI", report["selected_macro_f1_95ci"], "| saved artifacts OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    main(ap.parse_args().csv)
