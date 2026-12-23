"""Train the SMS spam classifier with the project settings."""

from pathlib import Path

import joblib
import csv
from urllib.request import urlopen
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


BASE_DIR = Path(__file__).resolve().parent
DATA_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
    "master/data/sms.tsv"
)
RANDOM_STATE = 42


def main():
    # The source file has two tab-separated columns and no header: label, message.
    with urlopen(DATA_URL) as response:
        rows = list(csv.reader(response.read().decode("utf-8").splitlines(), delimiter="\t"))
    rows = [(row[0], row[1]) for row in rows if len(row) >= 2 and row[0] in {"ham", "spam"}]
    texts = [text for _, text in rows]
    labels = [1 if label == "spam" else 0 for label, _ in rows]

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    joblib.dump(model, BASE_DIR / "spam_model.joblib")
    joblib.dump(vectorizer, BASE_DIR / "vectorizer.joblib")

    print(f"Rows: {len(rows)} (ham={labels.count(0)}, spam={labels.count(1)})")
    print(f"Train: {len(X_train)}; test: {len(X_test)}")
    print("Saved spam_model.joblib and vectorizer.joblib")


if __name__ == "__main__":
    main()
