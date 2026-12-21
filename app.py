from pathlib import Path
import re
import joblib
import streamlit as st

# =========================
# VERITY - Fake News Detector
# =========================
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "fake_news_model.pkl"

st.set_page_config(
    page_title="VERITY | News Intelligence",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

:root {
  --bg:#080e1b; --panel:#101b2e; --panel2:#13233b;
  --line:rgba(148,163,184,.17); --muted:#9aabc2;
  --white:#f4f7ff; --blue:#527fff; --cyan:#35d1c2;
}
html, body, [class*="css"] {font-family:Inter,sans-serif;}
.stApp {
  color:var(--white);
  background:
    radial-gradient(ellipse at 78% 0%,rgba(54,105,220,.19),transparent 32%),
    radial-gradient(ellipse at 4% 42%,rgba(35,196,181,.09),transparent 27%),
    var(--bg);
}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {
  background:#0b1424; border-right:1px solid var(--line);
}
[data-testid="stSidebar"] * {color:#dce7f7;}
.block-container {max-width:1320px;padding-top:2rem;padding-bottom:3rem;}
h1,h2,h3 {font-family:'Plus Jakarta Sans',sans-serif;}
.brand {display:flex;align-items:center;gap:12px;margin:4px 0 30px;}
.brand-icon {
  width:45px;height:45px;border-radius:15px;display:grid;place-items:center;
  background:linear-gradient(135deg,#527fff,#28c8bd);
  box-shadow:0 8px 26px rgba(67,125,255,.25);font-size:22px;
}
.brand-name {font:800 21px 'Plus Jakarta Sans';letter-spacing:.5px;color:#fff;}
.brand-sub {font-size:10px;letter-spacing:2px;text-transform:uppercase;color:#91a4bf;margin-top:2px;}
.hero {
  position:relative;overflow:hidden;padding:34px 38px;border-radius:24px;
  border:1px solid rgba(130,163,220,.2);
  background:linear-gradient(115deg,rgba(24,43,74,.98),rgba(13,26,46,.97));
  box-shadow:0 20px 60px rgba(0,0,0,.2);margin-bottom:28px;
}
.hero:after {
  content:"";position:absolute;width:270px;height:270px;right:-75px;top:-130px;
  border:1px solid rgba(121,165,255,.23);border-radius:50%;
  box-shadow:0 0 0 28px rgba(121,165,255,.035),0 0 0 58px rgba(121,165,255,.025);
}
.eyebrow {font-size:11px;font-weight:800;letter-spacing:2.2px;text-transform:uppercase;color:#78ded5;}
.hero h1 {font-size:clamp(30px,4vw,45px);line-height:1.12;color:white;margin:13px 0 12px;}
.hero p {max-width:690px;color:#b5c4d9;font-size:14px;line-height:1.8;margin:0;}
.pill {
  display:inline-block;margin-top:19px;padding:8px 13px;border-radius:30px;
  border:1px solid rgba(90,220,207,.25);background:rgba(53,209,194,.08);
  color:#91e6df;font-size:11px;font-weight:700;
}
.section-head {font:800 17px 'Plus Jakarta Sans';margin:5px 0 13px;color:#f5f8ff;}
.section-note {font-size:12px;color:#9aabc2;margin-top:-7px;margin-bottom:14px;}
/* Streamlit's real bordered containers become the panels */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background:linear-gradient(145deg,rgba(18,32,53,.98),rgba(12,23,40,.98));
  border:1px solid var(--line);border-radius:20px;padding:5px;
}
div[data-testid="stTextArea"] textarea {
  background:#0a1526!important;color:#f4f7ff!important;
  border:1px solid rgba(135,160,195,.27)!important;border-radius:14px!important;
  font-size:14px!important;line-height:1.7!important;
}
div[data-testid="stTextArea"] textarea:focus {
  border-color:#5b8cff!important;box-shadow:0 0 0 1px #5b8cff!important;
}
.stButton>button {
  min-height:49px;border:0;border-radius:13px;color:#fff!important;
  font-weight:800;background:linear-gradient(100deg,#527fff,#3868e4)!important;
  box-shadow:0 9px 25px rgba(59,112,240,.23);transition:.2s;
}
.stButton>button:hover {filter:brightness(1.1);transform:translateY(-1px);}
.stat {
  background:#0b1729;border:1px solid var(--line);border-radius:15px;
  padding:16px 18px;min-height:91px;
}
.stat-label {font-size:10px;color:#91a4bf;letter-spacing:1.3px;text-transform:uppercase;}
.stat-value {font:800 25px 'Plus Jakarta Sans';color:#fff;margin-top:8px;}
.result {padding:21px 23px;border-radius:17px;border:1px solid;margin:8px 0 17px;}
.result.fake {background:rgba(239,68,68,.09);border-color:rgba(248,113,113,.36);}
.result.real {background:rgba(34,197,94,.08);border-color:rgba(74,222,128,.32);}
.result-title {font:800 21px 'Plus Jakarta Sans';margin-bottom:6px;}
.result-desc {font-size:13px;color:#b7c5d8;line-height:1.7;}
.small-muted {font-size:12px;color:#9aabc2;line-height:1.7;}
div[data-testid="stProgress"]>div>div {background:linear-gradient(90deg,#527fff,#35d1c2);}
hr {border-color:var(--line)!important;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Sidebar
with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-icon">🔎</div>
      <div><div class="brand-name">VERITY</div>
      <div class="brand-sub">News intelligence</div></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### About VERITY")
    st.markdown(
        "An academic machine-learning project that analyzes English news text "
        "and estimates whether it resembles real or fake examples."
    )
    st.divider()
    st.markdown("**TECHNOLOGY STACK**")
    st.markdown("`NLP`  ·  `TF-IDF`  ·  `Naive Bayes`  ·  `Scikit-learn`")
    st.divider()
    st.markdown("**MODEL STATUS**")
    if MODEL_PATH.exists():
        st.success("Trained model detected")
    else:
        st.error("Model file not found")
    st.caption("Educational use only • Not a fact-checking service")


# Hero
st.markdown("""
<div class="hero">
  <div class="eyebrow">✦ &nbsp; AI-powered text analysis</div>
  <h1>Separate the signal<br>from the noise.</h1>
  <p>Analyze a news article with a machine-learning classifier. Paste the article below
  and receive an instant prediction with the model's confidence estimate.</p>
  <div class="pill">NLP &nbsp;·&nbsp; TF-IDF &nbsp;·&nbsp; MULTINOMIAL NAIVE BAYES</div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.55, 1], gap="large")

with left:
    st.markdown('<div class="section-head">01 / News article</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-note">Paste the article you want to analyze.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**Article content**")
        news_text = st.text_area(
            "News article",
            height=250,
            placeholder="Paste the full news article here. The model works best with English text...",
            label_visibility="collapsed",
        )
        word_count = len(news_text.split())
        st.markdown(
            f'<div class="small-muted">{word_count} words &nbsp; • &nbsp; For a better estimate, paste the full article.</div>',
            unsafe_allow_html=True,
        )
        analyze = st.button("Analyze article   →", use_container_width=True)

with right:
    st.markdown('<div class="section-head">02 / How it works</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-note">A quick look at the analysis pipeline.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("### 🧠 Machine learning analysis")
        st.markdown(
            '<div class="small-muted">Your text is cleaned, converted into numerical features '
            'using TF-IDF, then passed to the trained Naive Bayes classifier.</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown("🟢 **Real News**")
        st.markdown('<div class="small-muted">Patterns similar to real examples in the training data.</div>', unsafe_allow_html=True)
        st.markdown("🔴 **Fake News**")
        st.markdown('<div class="small-muted">Patterns similar to fake examples in the training data.</div>', unsafe_allow_html=True)

# Prediction
if analyze:
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run `python train.py` first.")
    elif len(news_text.strip()) < 30:
        st.warning("Please enter a longer article (at least 30 characters).")
    else:
        try:
            model = load_model()
            processed = clean_text(news_text)
            prediction = int(model.predict([processed])[0])
            probabilities = model.predict_proba([processed])[0]
            confidence = float(max(probabilities)) * 100

            st.markdown('<div class="section-head">03 / Analysis result</div>', unsafe_allow_html=True)
            if prediction == 1:
                st.markdown("""
                <div class="result fake">
                  <div class="result-title">🔴 Fake News pattern detected</div>
                  <div class="result-desc">The model found patterns more similar to fake-news examples in its training data.</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result real">
                  <div class="result-title">🟢 Real News pattern detected</div>
                  <div class="result-desc">The model found patterns more similar to real-news examples in its training data.</div>
                </div>
                """, unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    f'<div class="stat"><div class="stat-label">Model confidence</div><div class="stat-value">{confidence:.1f}%</div></div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f'<div class="stat"><div class="stat-label">Words analyzed</div><div class="stat-value">{word_count}</div></div>',
                    unsafe_allow_html=True,
                )
            st.progress(max(0.0, min(confidence / 100, 1.0)))
            st.caption("Confidence is the model's estimate, not proof that the article is true or false.")
        except Exception as exc:
            st.error(f"Could not analyze this article: {exc}")

st.markdown("""
<div style="text-align:center;color:#74859e;font-size:11px;padding:24px 0 8px;border-top:1px solid rgba(148,163,184,.13);margin-top:35px">
  VERITY · MACHINE LEARNING PROJECT &nbsp; | &nbsp; EDUCATIONAL USE ONLY
</div>
""", unsafe_allow_html=True)
