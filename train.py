from pathlib import Path
import re
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "model"

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    fake_path = DATA_DIR / "Fake.csv"
    true_path = DATA_DIR / "True.csv"

    if not fake_path.exists() or not true_path.exists():
        raise FileNotFoundError(
            "ضع Fake.csv و True.csv داخل مجلد dataset قبل تشغيل التدريب. "
            "راجع README.md لمعرفة مصدر البيانات."
        )

    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)

    for df, label in [(fake, 1), (true, 0)]:
        if "text" not in df.columns:
            raise ValueError("ملفات البيانات يجب أن تحتوي على عمود اسمه text.")
        df["label"] = label

    data = pd.concat([fake[["text", "label"]], true[["text", "label"]]], ignore_index=True)
    data = data.dropna(subset=["text"])
    data["text"] = data["text"].apply(clean_text)
    data = data[data["text"].str.len() > 0]
    data = data.drop_duplicates(subset=["text"])

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7, ngram_range=(1, 2))),
        ("classifier", MultinomialNB())
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n===== Evaluation Results =====")
    print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_test, predictions, zero_division=0):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=["Real News", "Fake News"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "fake_news_model.pkl")
    print(f"\nModel saved to: {MODEL_DIR / 'fake_news_model.pkl'}")

if __name__ == "__main__":
    main()
