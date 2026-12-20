"""
Spam Detection - Machine Learning course project
-------------------------------------------------
Classifies a text message as "spam" or "ham" using:
  1. CountVectorizer  -> turns the text into word-count numbers
  2. Multinomial Naive Bayes -> the classifier
Evaluated with accuracy, precision, recall and F1-score.

Run:  python spam_filter.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

DATA_PATH = "spam.csv"


# ---------------------------------------------------------------- 1. Load data
df = pd.read_csv(DATA_PATH)
print("Rows:", len(df))
print(df["label"].value_counts())


# ------------------------------------------------- 2. Split into train and test
# 80% for learning, 20% kept aside for an honest test.
# stratify keeps the spam/ham ratio the same in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"],
)
print("\nTrain:", X_train.shape, "Test:", X_test.shape)


# ---------------------------------------- 3. Turn the text into numbers (words)
# fit_transform learns the vocabulary from the TRAINING text only.
# The test text is only transformed, using that same vocabulary.
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print("Vocabulary size:", len(vectorizer.vocabulary_))


# ------------------------------------------------------------- 4. Train the model
model = MultinomialNB()
model.fit(X_train_vec, y_train)


# ----------------------------------------------------------------- 5. Evaluate
y_pred = model.predict(X_test_vec)

print("\nAccuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, pos_label="spam"), 4))
print("Recall   :", round(recall_score(y_test, y_pred, pos_label="spam"), 4))
print("F1-score :", round(f1_score(y_test, y_pred, pos_label="spam"), 4))
print("\n", classification_report(y_test, y_pred))


# ------------------------------------------------------- 6. Try your own message
def classify(text):
    """Return 'spam' or 'ham' for one message."""
    vec = vectorizer.transform([text])
    return model.predict(vec)[0]


if __name__ == "__main__":
    samples = [
        "Congratulations! You won a free iPhone, click here to claim your prize",
        "Hey, are we still meeting at 6 tomorrow?",
    ]
    print("\nSample predictions:")
    for s in samples:
        print(f"  {classify(s):<5} <- {s}")
