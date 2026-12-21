
import pandas as pd
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Load dataset
data = pd.read_csv("spam.csv")

# Text preprocessing function
def preprocess_text(text):

    # 1. Convert to lowercase
    text = text.lower()

    # 2. Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    # 3. Remove numbers
    text = re.sub(r'\d+', '', text)

    # 4. Tokenization
    words = text.split()

    # 5. Remove stop words
    words = [word for word in words
             if word not in ENGLISH_STOP_WORDS]

    return " ".join(words)


# Apply preprocessing
data["clean_message"] = data["message"].apply(preprocess_text)

# Compare original and cleaned messages
print(data[["message", "clean_message"]].head(10))






import pandas as pd
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("spam.csv")

# Text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)

    words = text.split()

    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


data["clean_message"] = data["message"].apply(preprocess_text)

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    data["clean_message"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"]
)

# Convert text into numbers
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Create and train the model
model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

# Make predictions
y_pred = model.predict(X_test_tfidf)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
