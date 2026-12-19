"""واجهة ويب لمشروع تصنيف المخلفات (Streamlit).

التشغيل:
    streamlit run app.py

لازم تكون دريّبت الموديل الأول (python train.py) عشان outputs/best_model.pt يكون موجود.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from predict import load_model

MODEL_PATH = Path("outputs/best_model.pt")
OUT_DIR = Path("outputs")
LOW_CONFIDENCE = 0.60

# نصايح لكل فئة (المفاتيح لازم تطابق أسماء الفولدرات في data/)
TIPS = {
    "e-waste": ("⚠️ مخلفات إلكترونية",
                "ماترميهاش في الزبالة العادية. سلّمها لنقطة تجميع أو مركز تدوير إلكترونيات، "
                "لأن فيها معادن ثمينة ومواد سامة زي الرصاص والزئبق."),
    "organic": ("🌱 مخلفات عضوية",
                "بقايا أكل ونباتات. ينفع تتحوّل لسماد (كمبوست) بدل ما تروح للمقلب."),
    "recyclable": ("♻️ قابلة لإعادة التدوير",
                   "بلاستيك أو ورق أو زجاج أو معدن. افصلها نضيفة وناشفة في حاوية التدوير."),
}

TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

st.set_page_config(page_title="Waste Sorting", page_icon="♻️", layout="wide")


@st.cache_resource
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(MODEL_PATH, device)
    return model, classes, device


def classify(img, model, classes, device):
    x = TF(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[0].cpu().numpy()
    return probs


def show_result(img, name, model, classes, device):
    probs = classify(img, model, classes, device)
    top = int(probs.argmax())
    cls, conf = classes[top], float(probs[top])
    title, tip = TIPS.get(cls, (cls, ""))

    col_img, col_res = st.columns([1, 1.2])
    with col_img:
        st.image(img, caption=name, width="stretch")
    with col_res:
        st.subheader(title)
        st.metric("الثقة (Confidence)", f"{conf:.1%}")
        if conf < LOW_CONFIDENCE:
            st.warning("الموديل مش متأكد من النتيجة دي. جرّب صورة أوضح أو بخلفية أبسط.")
        if tip:
            st.markdown(f"<div dir='rtl' style='text-align:right'>{tip}</div>", unsafe_allow_html=True)
        st.bar_chart(pd.DataFrame({"probability": probs}, index=classes))


def tab_classify(model, classes, device):
    mode = st.radio("مصدر الصورة", ["رفع صور", "الكاميرا"], horizontal=True)
    if mode == "رفع صور":
        files = st.file_uploader("اختار صورة أو أكتر", type=["jpg", "jpeg", "png", "webp"],
                                 accept_multiple_files=True)
        for f in files or []:
            show_result(Image.open(f), f.name, model, classes, device)
            st.divider()
    else:
        shot = st.camera_input("صوّر المخلف")
        if shot:
            show_result(Image.open(shot), "camera", model, classes, device)


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def tab_performance():
    cnn = read_json(OUT_DIR / "metrics.json")
    rf = read_json(OUT_DIR / "rf_metrics.json")
    if not cnn:
        st.info("مفيش نتايج تقييم لسه. شغّل python train.py الأول.")
        return

    st.subheader("CNN (ResNet18)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{cnn['accuracy']:.2%}")
    c2.metric("F1 macro", f"{cnn['f1_macro']:.2%}")
    c3.metric("F1 weighted", f"{cnn['f1_weighted']:.2%}")

    if rf:
        st.subheader("المقارنة مع Random Forest")
        df = pd.DataFrame({
            "CNN": [cnn["accuracy"], cnn["f1_macro"], cnn["f1_weighted"]],
            "Random Forest": [rf["accuracy"], rf["f1_macro"], rf["f1_weighted"]],
        }, index=["Accuracy", "F1 macro", "F1 weighted"])
        st.dataframe(df.style.format("{:.3f}"), width="stretch")
        st.bar_chart(df)
    else:
        st.caption("شغّل python rf_baseline.py عشان تظهر مقارنة Random Forest.")

    if cnn.get("f1_per_class"):
        st.subheader("F1 لكل فئة (CNN)")
        st.bar_chart(pd.Series(cnn["f1_per_class"], name="F1"))

    col_a, col_b = st.columns(2)
    if (OUT_DIR / "confusion_matrix.png").exists():
        col_a.image(str(OUT_DIR / "confusion_matrix.png"), caption="Confusion Matrix")
    if (OUT_DIR / "training_curves.png").exists():
        col_b.image(str(OUT_DIR / "training_curves.png"), caption="Training Curves")

    if (OUT_DIR / "report.txt").exists():
        with st.expander("Classification Report"):
            st.code((OUT_DIR / "report.txt").read_text())


def main():
    st.title("♻️ Waste Sorting - تصنيف المخلفات")
    if not MODEL_PATH.exists():
        st.error("ملف الموديل مش موجود (outputs/best_model.pt). شغّل الأول: python train.py --data_dir data")
        st.stop()

    model, classes, device = get_model()
    with st.sidebar:
        st.header("عن المشروع")
        st.write("موديل CNN (ResNet18) بيصنّف صورة المخلف.")
        st.write("الفئات:", ", ".join(classes))
        st.caption(f"Device: {device}")

    t1, t2 = st.tabs(["🔍 تصنيف", "📊 أداء الموديل"])
    with t1:
        tab_classify(model, classes, device)
    with t2:
        tab_performance()


main()