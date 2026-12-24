from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
THRESHOLD = 0.3

model = joblib.load(BASE_DIR / "spam_model.joblib")
vectorizer = joblib.load(BASE_DIR / "vectorizer.joblib")

app = FastAPI(title="Spam Detector", description="SMS spam/ham classifier")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@app.post("/predict")
def predict(msg: Message):
    spam_probability = float(model.predict_proba(vectorizer.transform([msg.text]))[0, 1])
    return {
        "label": "spam" if spam_probability >= THRESHOLD else "ham",
        "spam_probability": round(spam_probability, 4),
    }


@app.get("/")
def home():
    return {"status": "ok"}
