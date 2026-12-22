import string
import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# Download NLTK stopwords if not already present
nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))


def preprocess_text(text):
    # Convert text to lowercase
    text = str(text).lower()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove stopwords
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)


# 1. Load the CSV dataset (columns: label, message)
df = pd.read_csv("spam.csv")

# 2. Preprocess all messages
df["clean_message"] = df["message"].apply(preprocess_text)

# 3. Convert labels to numbers (spam = 1, ham = 0)
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

# 4. Split data into 80% training and 20% testing sets
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_message"],
    df["label_num"],
    test_size=0.2,
    random_state=42,
    stratify=df["label_num"],
)

# 5. Convert text into TF-IDF numeric features
# Fit only on training data, then transform both train and test sets
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 6. Train the Multinomial Naive Bayes model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# 7. Make predictions on the test set and evaluate performance
y_pred = model.predict(X_test_tfidf)
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1-score : {f1_score(y_test, y_pred):.4f}")


# 8. Function to test a new message and print Spam or Ham
def predict_message(message):
    cleaned = preprocess_text(message)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    label = "Spam" if prediction == 1 else "Ham"
    print(f"Message: {message!r} -> {label}")


# Example predictions
if __name__ == "__main__":
    predict_message("Congratulations! You won a free $1000 gift card. Click here to claim now!")
    predict_message("Hey, are we still meeting for lunch at 1pm?")
