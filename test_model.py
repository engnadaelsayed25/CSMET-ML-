from pathlib import Path
import joblib


BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "spam_model.joblib"


def load_model():
    """Load the trained spam detection model."""

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained model not found. Run train_model.py first."
        )

    return joblib.load(MODEL_FILE)


def predict_email(model, message):
    """Classify an email and handle unknown words."""

    vectorizer = model.named_steps["tfidf"]

    # Convert the message into TF-IDF features.
    transformed_text = vectorizer.transform([message])

    # Check whether the message contains known training vocabulary.
    if transformed_text.nnz == 0:
        print("\n========== PREDICTION RESULT ==========")
        print("Result: UNKNOWN")
        print("No recognizable words were found.")
        print("Please enter a meaningful email message.")
        return

    # Predict the email category.
    prediction = model.predict([message])[0]

    probabilities = model.predict_proba([message])[0]
    classes = list(model.classes_)

    spam_probability = probabilities[classes.index("spam")]
    ham_probability = probabilities[classes.index("ham")]

    print("\n========== PREDICTION RESULT ==========")

    if prediction == "spam":
        print("Result: SPAM - Unwanted Email")
    else:
        print("Result: HAM - Normal Email")

    print(f"Spam probability: {spam_probability:.2%}")
    print(f"Ham probability: {ham_probability:.2%}")


def main():

    print("Loading trained model...")

    model = load_model()

    print("Model loaded successfully!")

    print("\nEmail Spam Detection")
    print("Enter an email message to classify.")
    print("Type 'exit' to close the program.")

    while True:

        message = input("\nEnter email message: ").strip()

        if message.lower() in ("exit", "quit"):
            print("Program closed.")
            break

        if not message:
            print("Please enter a message.")
            continue

        try:
            predict_email(model, message)

        except Exception as error:
            print("Prediction error:", error)


if __name__ == "__main__":
    main()