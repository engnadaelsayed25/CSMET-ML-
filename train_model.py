from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "emails.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "spam_model.joblib"


def load_dataset():
    """Load and validate the prepared email dataset."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "emails.csv was not found inside the data folder."
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset must contain text and label columns."
        )

    df = df.dropna(subset=["text", "label"]).copy()

    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.lower().str.strip()

    df = df[df["label"].isin(["ham", "spam"])]
    df = df[df["text"] != ""]

    # Remove duplicate messages to reduce data leakage.
    df = df.drop_duplicates(subset=["text"])

    if df["label"].nunique() != 2:
        raise ValueError(
            "Dataset must contain both ham and spam messages."
        )

    if df["label"].value_counts().min() < 2:
        raise ValueError(
            "Each class must contain at least two messages."
        )

    return df


def build_model():
    """Create the TF-IDF and Naive Bayes pipeline."""

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                max_features=20000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
           MultinomialNB(alpha=0.5, fit_prior=False)
        )
    ])

    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model using classification metrics."""

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    print("\n========== MODEL RESULTS ==========")

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_test,
            predictions,
            labels=["ham", "spam"],
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["ham", "spam"]
    )

    print("========== CONFUSION MATRIX ==========")
    print("Rows = Actual, Columns = Predicted")
    print("Labels = ham, spam")
    print(matrix)


def main():

    print("Loading email dataset...")

    df = load_dataset()

    print("\nDataset loaded successfully.")
    print("Total messages:", len(df))

    print("\nClass distribution:")
    print(df["label"].value_counts())

    # Separate text and labels.
    X = df["text"]
    y = df["label"]

    # Split data into training and testing sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining messages:", len(X_train))
    print("Testing messages:", len(X_test))

    # Build and train the model.
    print("\nBuilding the model...")

    model = build_model()

    print("Training Naive Bayes...")

    model.fit(X_train, y_train)

    print("Training completed successfully.")

    # Evaluate the model.
    evaluate_model(
        model,
        X_test,
        y_test
    )

    # Save the trained model.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_FILE)

    print("\nModel saved successfully!")
    print("Model location:", MODEL_FILE)


if __name__ == "__main__":
    main()