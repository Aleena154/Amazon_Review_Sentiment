# Amazon device review sentiment classifier

A multiclass NLP project. It reads an Amazon review and predicts whether it is **Negative**, **Neutral** or **Positive**, and a Streamlit app lets you try it on your own text.

- **Dataset:** Datafiniti, *Consumer Reviews of Amazon Products*, https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products (file used: `Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv`, 5,000 reviews)
- **Input column:** `reviews.text`
- **Target column:** `sentiment`, built from `reviews.rating` (1-2 stars = Negative, 3 = Neutral, 4-5 = Positive)
- **Live app:** amazonreviewsentiment.streamlit.app/
- **GitHub:** github.com/Aleena154/Amazon_Review_Sentiment.git<img width="883" height="80" alt="image" src="https://github.com/user-attachments/assets/7691325c-b42f-435f-8d12-58ec598838c9" />


## What is in this folder

| Path | What it is |
|---|---|
| `sentiment_classification.ipynb` | Full walkthrough with outputs: dataset info, class distribution, missing values and duplicates, cleaning, TF-IDF, four models, metrics, confusion matrices, saving the model |
| `train.py` | The same pipeline as a script. Writes the model, vectorizer and everything in `results/` |
| `text_utils.py` | The cleaning function, shared by training and the app |
| `app.py` | Streamlit app |
| `models/model.pkl`, `models/vectorizer.pkl` | Saved Logistic Regression model and TF-IDF vectorizer |
| `data/reviews_clean.csv` | The columns used, after removing duplicates (the original file is 95 MB and not in the repo) |
| `results/` | Model comparison table, classification reports, confusion matrices, charts, dataset report |
| `Final_Presentation.pptx` | Slides |

## Run it

```bash
pip install -r requirements.txt            # app only
pip install -r requirements-dev.txt        # also needed for training and the notebook
streamlit run app.py
```

To retrain, download the CSV from Kaggle and run `python train.py --csv path/to/Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv`. For the notebook, put the CSV next to it.

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repository (the `.gitignore` already keeps the 95 MB original CSV out).
2. Go to https://share.streamlit.io, sign in with GitHub and choose **Create app**.
3. Pick the repository, branch `main`, and main file `app.py`, then deploy.
4. Copy the `.streamlit.app` link into this README and into the last slide.

`requirements.txt` pins scikit-learn to the version used to save the model. If you change it, retrain so the pickle files match.

## Data checks

- 5,000 rows, 24 columns. No missing review text or rating (13 missing titles, not used).
- 615 review texts appear more than once, because the same review was scraped from several retailers. I kept the first copy of each so the same text cannot be in both train and test.
- One more review became empty after cleaning, which leaves **4,384** reviews: 4,114 Positive, 175 Neutral, 95 Negative.

## Preprocessing

Lowercase, remove HTML and URLs, expand contractions, keep letters only, remove stop words except negations (*not*, *no*, *never*), Porter stemming. Features are TF-IDF over words and word pairs (words in fewer than 2 reviews dropped).

## Results

Stratified 80/20 split (3,507 train, 877 test). Each model was tuned with 5-fold cross-validation on the training set, scored by macro-F1. The model was chosen on that cross-validated score, and the test set was used only for the final numbers.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | CV macro-F1 |
|---|---|---|---|---|---|
| Multinomial Naive Bayes | 0.910 | 0.536 | 0.577 | 0.554 | 0.499 |
| **Logistic Regression** | 0.926 | 0.527 | 0.477 | 0.497 | 0.519 |
| Linear SVM | 0.934 | 0.557 | 0.436 | 0.470 | 0.505 |
| Decision Tree | 0.863 | 0.387 | 0.421 | 0.398 | 0.414 |

Per-class F1 for Logistic Regression: Positive 0.96, Negative 0.35, Neutral 0.18. The 95% bootstrap interval for its macro-F1 is 0.41 to 0.58.

Accuracy looks high for every model because 94% of reviews are Positive. Macro-F1 is the fair number. Naive Bayes has a higher test macro-F1, but the test set holds only 19 Negative and 35 Neutral reviews, so that difference is inside the noise and I did not switch models because of it.

## Limitations

- Very little Negative and Neutral data, so those classes are weak (Neutral most of all).
- All reviews are about Amazon devices, so other kinds of products may be predicted worse.
- TF-IDF cannot read sarcasm or reviews that mix praise and complaints.
