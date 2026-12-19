from pathlib import Path

import joblib
from flask import Flask, render_template, request


# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_model.joblib"

app = Flask(__name__)


# Load the trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)
vectorizer = model.named_steps["tfidf"]


def predict_email(message):
    """Predict whether an email is spam or ham."""

    transformed_text = vectorizer.transform([message])

    # Handle messages with no recognized vocabulary.
    if transformed_text.nnz == 0:
        return {
            "status": "unknown",
            "title": "UNKNOWN",
            "description": "No recognizable words were found."
        }

    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]

    classes = list(model.classes_)

    spam_probability = float(
        probabilities[classes.index("spam")]
    )

    ham_probability = float(
        probabilities[classes.index("ham")]
    )

    if prediction == "spam":
        status = "spam"
        title = "SPAM - Unwanted Email"
        description = "This message is classified as spam."

    else:
        status = "ham"
        title = "HAM - Normal Email"
        description = "This message is classified as a normal email."

    return {
        "status": status,
        "title": title,
        "description": description,
        "spam_probability": spam_probability,
        "ham_probability": ham_probability
    }


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None
    message = ""

    if request.method == "POST":

        message = request.form.get("message", "").strip()

        if not message:
            error = "Please enter an email message."

        elif len(message) > 20000:
            error = "Message is too long. Maximum length is 20000 characters."

        else:
            try:
                result = predict_email(message)

            except Exception:
                app.logger.exception("Email prediction failed")
                error = "Could not analyze this message."

    return render_template(
        "index.html",
        message=message,
        result=result,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)