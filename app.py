"""
Simple web interface / واجهة بسيطة
Run:  streamlit run app.py   (after running house_price_prediction.py once)
"""
import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")
st.title("🏠 House Price Prediction | توقع سعر العقار")
st.caption("النتيجة تقدير من الموديل وليست سعرًا مؤكدًا — The result is a model estimate, not a guaranteed price.")


@st.cache_resource
def load():
    model = joblib.load("outputs/best_model.joblib")
    meta = json.load(open("outputs/meta.json", encoding="utf-8"))
    return model, meta


model, meta = load()
values = {}

for col, info in meta["numeric"].items():
    lo, hi, med = info["min"], info["max"], info["median"]
    values[col] = st.slider(col, float(lo), float(hi), float(med))

for col, options in meta["categorical"].items():
    values[col] = st.selectbox(col, options)

if st.button("Predict | توقّع"):
    row = pd.DataFrame([values])[meta["columns_order"]]
    pred = model.predict(row)[0]
    st.success(f"Estimated {meta['target']}: {pred:,.3f}")
