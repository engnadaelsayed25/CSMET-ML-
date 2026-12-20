import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Small sample dataset for learning purposes
messages = [
    "Congratulations you won a free prize claim now",
    "Win cash now click this link",
    "Free entry in our weekly competition",
    "Urgent you have won a gift card",
    "Get a loan approved instantly",
    "You are selected for a free vacation",
    "Claim your reward now",
    "Limited offer buy now and save money",
    "Click here to get free money",
    "Earn money from home fast",
    "Hi, are we still meeting tomorrow?",
    "Please send me the lecture notes",
    "Your appointment is confirmed for Monday",
    "Can you call me when you arrive?",
    "The meeting starts at 10 am",
    "Thanks for your help yesterday",
    "I will send the project file tonight",
    "Are you coming to class today?",
    "Please review the attached document",
    "Dinner is at seven, see you there"
]
labels = ["Spam"] * 10 + ["Ham"] * 10

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])
model.fit(messages, labels)

st.set_page_config(page_title="Email Spam Detector", page_icon="📩")
st.title("📩 Email Spam Detection")
st.write("Write a message and the model will classify it as Spam or Ham.")

user_message = st.text_area("Enter your message:", height=150)

if st.button("Classify Message", type="primary"):
    if not user_message.strip():
        st.warning("Please enter a message first.")
    else:
        prediction = model.predict([user_message])[0]
        probabilities = model.predict_proba([user_message])[0]
        confidence = max(probabilities) * 100

        if prediction == "Spam":
            st.error("🚨 Prediction: SPAM (Unwanted message)")
        else:
            st.success("✅ Prediction: HAM (Normal message)")
        st.write(f"Model confidence: **{confidence:.1f}%**")
        st.caption("Educational demo trained on a very small sample dataset; results are not guaranteed.")

with st.expander("Example messages"):
    st.write("Spam: Congratulations! You won a free gift. Click now!")
    st.write("Ham: Hi, please send me the homework when you can.")
