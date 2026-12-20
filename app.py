from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st


# ---------------------------- Language support ----------------------------
TRANSLATIONS = {
    "English": {
        "app_title": "Heart Disease Classification",
        "tagline": "A machine-learning demonstration for exploring heart-disease classification models.",
        "warning": "Educational use only. This application is not a medical device and must not be used to diagnose, rule out, or make treatment decisions about heart disease.",
        "language": "Language / اللغة",
        "navigate": "Navigate",
        "prediction": "Prediction",
        "dashboard": "Model Dashboard",
        "about": "About Project",
        "selected_model": "Selected model",
        "chosen_model": "Chosen from the trained model comparison.",
        "patient_info": " Patient information",
        "patient_hint": "Select clear category labels and enter the numerical measurements.",
        "predict": " RUN PREDICTION",
        "valid_values": "Please provide valid values for every field.",
        "prediction_result": " Prediction result",
        "positive_result": "Model output: Disease class (1)",
        "positive_desc": "The model classified this input in the positive class.",
        "negative_result": "Model output: No disease class (0)",
        "negative_desc": "The model classified this input in the negative class.",
        "probability": "Estimated probability for positive class",
        "probability_note": "This probability is a model output, not a clinically validated risk estimate.",
        "prediction_error": "Prediction could not be completed",
        "dashboard_title": " Model performance dashboard",
        "no_scores": "Model comparison results are not available yet. Run `python -m src.train` first.",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-Score",
        "best_model": "Best model",
        "comparison": "Model comparison",
        "performance": "Performance by algorithm",
        "confusion": "Confusion matrices",
        "no_confusion": "Confusion-matrix images are not available yet. Run `python -m src.evaluate`.",
        "overall_chart": " Overall evaluation chart",
        "about_title": " About this project",
        "objective": "Project objective",
        "objective_text": "Compare machine-learning classifiers that estimate the dataset target from patient attributes.",
        "algorithms": "Algorithms",
        "workflow": "Workflow",
        "workflow_text": "Data cleaning → preprocessing → model training → evaluation → prediction.",
        "important": "Important: this university/educational project is not intended for clinical use.",
        "model_missing": "The trained model has not been created yet. Put the dataset at `dataset/heart.csv`, then run `python -m src.train` from the project folder.",
        "model_load_error": "Could not load the trained model files",
        "not_available": "Not available",
        "female": "Female", "male": "Male",
        "typical": "Typical Angina", "atypical": "Atypical Angina",
        "non_anginal": "Non-anginal Pain", "asymptomatic": "Asymptomatic",
        "fbs_no": "No — 120 mg/dl or below", "fbs_yes": "Yes — above 120 mg/dl",
        "normal": "Normal", "st_abnormal": "ST-T Wave Abnormality",
        "lvh": "Left Ventricular Hypertrophy", "no": "No", "yes": "Yes",
        "upsloping": "Upsloping", "flat": "Flat", "downsloping": "Downsloping",
        "unknown": "Unknown", "fixed": "Fixed Defect", "reversible": "Reversible Defect",
        "age": "Age", "trestbps": "Resting Blood Pressure", "chol": "Cholesterol",
        "thalach": "Maximum Heart Rate", "oldpeak": "ST Depression",
        "sex": "Sex", "cp": "Chest Pain Type", "fbs": "Fasting Blood Sugar",
        "restecg": "Resting ECG", "exang": "Exercise-Induced Angina",
        "slope": "ST Segment Slope", "ca": "Major Vessels", "thal": "Thalassemia",
        "vessels": "vessel(s)",
    },
    "العربية": {
        "app_title": "تصنيف أمراض القلب",
        "tagline": "نظام تجريبي باستخدام تعلم الآلة لاستكشاف نماذج تصنيف أمراض القلب.",
        "warning": "لأغراض تعليمية فقط. هذا التطبيق ليس جهازًا طبيًا ولا يُستخدم لتشخيص أمراض القلب أو استبعادها أو اتخاذ قرارات علاجية.",
        "language": "اللغة / Language",
        "navigate": "التنقل",
        "prediction": "التنبؤ",
        "dashboard": "لوحة نتائج النماذج",
        "about": "عن المشروع",
        "selected_model": "النموذج المختار",
        "chosen_model": "تم اختياره بناءً على مقارنة النماذج التي تم تدريبها.",
        "patient_info": " بيانات المريض",
        "patient_hint": "اختر الوصف المناسب للبيانات التصنيفية وأدخل القياسات الرقمية.",
        "predict": " تنفيذ التنبؤ",
        "valid_values": "من فضلك أدخل قيمًا صحيحة في جميع الخانات.",
        "prediction_result": " نتيجة التنبؤ",
        "positive_result": "نتيجة النموذج: الفئة الإيجابية (وجود المرض حسب تصنيف البيانات)",
        "positive_desc": "صنّف النموذج هذه المدخلات ضمن الفئة الإيجابية.",
        "negative_result": "نتيجة النموذج: الفئة السلبية (عدم وجود المرض حسب تصنيف البيانات)",
        "negative_desc": "صنّف النموذج هذه المدخلات ضمن الفئة السلبية.",
        "probability": "الاحتمالية المقدّرة للفئة الإيجابية",
        "probability_note": "هذه قيمة ناتجة عن النموذج وليست تقديرًا طبيًا معتمدًا للمخاطر.",
        "prediction_error": "تعذر تنفيذ التنبؤ",
        "dashboard_title": " لوحة أداء نماذج تعلم الآلة",
        "no_scores": "نتائج مقارنة النماذج غير متاحة بعد. شغّل `python -m src.train` أولًا.",
        "accuracy": "الدقة الكلية",
        "precision": "الإحكام",
        "recall": "الاستدعاء",
        "f1": "مقياس F1",
        "best_model": "أفضل نموذج",
        "comparison": "مقارنة النماذج",
        "performance": "أداء الخوارزميات",
        "confusion": "مصفوفات الالتباس",
        "no_confusion": "صور مصفوفات الالتباس غير متاحة بعد. شغّل `python -m src.evaluate`.",
        "overall_chart": " الرسم البياني العام للتقييم",
        "about_title": " عن المشروع",
        "objective": "هدف المشروع",
        "objective_text": "مقارنة نماذج تعلم الآلة التي تتوقع فئة الهدف في مجموعة البيانات اعتمادًا على الخصائص الصحية.",
        "algorithms": "الخوارزميات",
        "workflow": "خطوات العمل",
        "workflow_text": "تنظيف البيانات ← التجهيز المسبق ← تدريب النماذج ← التقييم ← التنبؤ.",
        "important": "مهم: هذا المشروع جامعي وتعليمي، وليس مخصصًا للاستخدام الطبي.",
        "model_missing": "لم يتم إنشاء النموذج المدرب بعد. ضع ملف البيانات في `dataset/heart.csv` ثم شغّل `python -m src.train` من مجلد المشروع.",
        "model_load_error": "تعذر تحميل ملفات النموذج المدرب",
        "not_available": "غير متاح",
        "female": "أنثى", "male": "ذكر",
        "typical": "ذبحة صدرية نمطية", "atypical": "ذبحة صدرية غير نمطية",
        "non_anginal": "ألم غير ناتج عن الذبحة", "asymptomatic": "دون أعراض",
        "fbs_no": "لا — 120 أو أقل mg/dl", "fbs_yes": "نعم — أعلى من 120 mg/dl",
        "normal": "طبيعي", "st_abnormal": "اضطراب موجة ST-T",
        "lvh": "تضخم البطين الأيسر", "no": "لا", "yes": "نعم",
        "upsloping": "صاعد", "flat": "مستوٍ", "downsloping": "هابط",
        "unknown": "غير معروف", "fixed": "خلل ثابت", "reversible": "خلل قابل للعكس",
        "age": "العمر", "trestbps": "ضغط الدم أثناء الراحة", "chol": "الكوليسترول",
        "thalach": "أقصى معدل لضربات القلب", "oldpeak": "انخفاض مقطع ST",
        "sex": "النوع", "cp": "نوع ألم الصدر", "fbs": "سكر الدم أثناء الصيام",
        "restecg": "رسم القلب أثناء الراحة", "exang": "ذبحة أثناء المجهود",
        "slope": "ميل مقطع ST", "ca": "عدد الأوعية الدموية الرئيسية", "thal": "نتيجة اختبار Thal",
        "vessels": "وعاء/أوعية",
    }
}

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
VIZ_DIR = ROOT / "visualizations"
DATA_PATH = ROOT / "dataset" / "heart.csv"
MODEL_PATH = MODEL_DIR / "best_model.pkl"
META_PATH = MODEL_DIR / "metadata.json"
SCORES_PATH = MODEL_DIR / "model_comparison.csv"

st.set_page_config(
    page_title=" Heart Disease | Home",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Language selector is shown at the top of the sidebar.
lang = st.sidebar.selectbox("Language / اللغة", ["English", "العربية"], index=0)
def tr(key):
    return TRANSLATIONS[lang].get(key, key)

if lang == "العربية":
    st.markdown("""
    <style>
    html, body, [class*="css"] { direction: rtl; text-align: right; }
    .block-container { direction: rtl; }
    [data-testid="stSidebar"] { direction: rtl; }
    [data-testid="stSelectbox"], [data-testid="stNumberInput"] { direction: rtl; }
    </style>
    """, unsafe_allow_html=True)

# ---------------------------- Neon UI theme ----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --bg: #080914;
  --panel: #111426;
  --panel2: #171b32;
  --line: rgba(157, 123, 255, .22);
  --purple: #9b72ff;
  --cyan: #42d9f5;
  --pink: #ff5db1;
  --muted: #a8aec8;
}
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
  background:
    radial-gradient(ellipse at 12% 0%, rgba(104, 62, 205, .20), transparent 35%),
    radial-gradient(ellipse at 92% 10%, rgba(22, 170, 210, .13), transparent 30%),
    var(--bg);
  color: #f5f4ff;
}
.block-container { max-width: 1450px; padding-top: 1.6rem; padding-bottom: 3rem; }
[data-testid="stHeader"] { background: rgba(8,9,20,.72); }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #111329 0%, #0b0d1c 100%);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] * { color: #e9e7ff; }
.hero {
  border: 1px solid rgba(155,114,255,.38);
  border-radius: 26px;
  padding: 30px 34px;
  background: linear-gradient(115deg, rgba(67,43,139,.72), rgba(17,105,139,.38)),
              radial-gradient(circle at 85% 15%, rgba(66,217,245,.22), transparent 35%);
  box-shadow: 0 0 38px rgba(128,82,255,.13), inset 0 1px 0 rgba(255,255,255,.08);
  margin-bottom: 18px;
}
.hero h1 { font-size: clamp(2rem, 4vw, 3.2rem); font-weight: 800; margin: 0; letter-spacing: -1.5px; }
.hero p { color: #d2d6f5; margin: 10px 0 0; font-size: 1rem; }
.eyebrow { color: #66e5ff; font-size: .76rem; font-weight: 800; letter-spacing: 2px; text-transform: uppercase; }
.section-title { font-size: 1.25rem; font-weight: 750; margin: 1.2rem 0 .8rem; }
.panel {
  background: linear-gradient(145deg, rgba(23,27,50,.94), rgba(14,17,34,.96));
  border: 1px solid var(--line);
  border-radius: 19px;
  padding: 18px 20px;
  box-shadow: 0 12px 34px rgba(0,0,0,.18);
}
.kpi {
  background: linear-gradient(145deg, rgba(29,31,62,.96), rgba(15,20,39,.96));
  border: 1px solid rgba(155,114,255,.32);
  border-radius: 18px;
  padding: 17px 19px;
}
.kpi-label { color: #aeb4d2; font-size: .82rem; }
.kpi-value { color: #fff; font-size: 1.65rem; font-weight: 800; margin-top: 5px; }
.kpi-sub { color: #6edff4; font-size: .75rem; margin-top: 3px; }
div[data-testid="stForm"] {
  background: linear-gradient(145deg, rgba(20,24,46,.95), rgba(12,15,30,.98));
  border: 1px solid rgba(155,114,255,.34);
  border-radius: 22px;
  padding: 22px;
}
.stTextInput input, .stNumberInput input, div[data-baseweb="select"] > div {
  background-color: #171b32 !important;
  color: #f6f4ff !important;
  border-color: rgba(155,114,255,.30) !important;
  border-radius: 11px !important;
}
label, .stMarkdown, p { color: #e9e8f8; }
.stButton > button, .stFormSubmitButton > button {
  background: linear-gradient(95deg, #8757ff, #b34dff 55%, #28c9e8);
  color: white; border: 0; border-radius: 12px; font-weight: 800;
  min-height: 3rem; box-shadow: 0 5px 22px rgba(139,82,255,.28);
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
  border: 1px solid #75e9ff; color: white; filter: brightness(1.08);
}
div[data-testid="stMetric"] {
  background: rgba(22,26,49,.78); border: 1px solid var(--line);
  padding: 13px 15px; border-radius: 15px;
}
div[data-testid="stMetricLabel"] { color: #b8bdd8; }
div[data-testid="stMetricValue"] { color: #fff; }
hr { border-color: rgba(155,114,255,.20); }
.small-muted { color: #a8aec8; font-size: .86rem; }
.result-good {
  border: 1px solid rgba(66,217,245,.5); background: rgba(20,126,150,.14);
  border-radius: 17px; padding: 18px;
}
.result-alert {
  border: 1px solid rgba(255,93,177,.5); background: rgba(151,38,103,.15);
  border-radius: 17px; padding: 18px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------- Header ----------------------------
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">AI • MACHINE LEARNING • HEALTH ANALYTICS</div>
  <h1>{tr("app_title")}</h1>
  <p>{tr("tagline")}</p>
</div>
""", unsafe_allow_html=True)

st.warning(tr("warning"))

# ---------------------------- Load artifacts ----------------------------
if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(tr("model_missing"))
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    features = metadata["features"]
except Exception as exc:
    st.error(f"{tr('model_load_error')}: {exc}")
    st.stop()

# ---------------------------- Category labels ----------------------------
def dataset_values(column):
    if DATA_PATH.exists():
        try:
            frame = pd.read_csv(DATA_PATH)
            frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
            if column in frame.columns:
                vals = pd.to_numeric(frame[column], errors="coerce").dropna().unique().tolist()
                return sorted(int(v) if float(v).is_integer() else float(v) for v in vals)
        except Exception:
            return None
    return None

def category_options(column):
    vals = dataset_values(column)
    if column == "sex":
        return [(0, tr("female")), (1, tr("male"))]
    if column == "cp":
        if vals and 4 in vals and 0 not in vals:
            return [(1, tr("typical")), (2, tr("atypical")),
                    (3, tr("non_anginal")), (4, tr("asymptomatic"))]
        return [(0, tr("typical")), (1, tr("atypical")),
                (2, tr("non_anginal")), (3, tr("asymptomatic"))]
    if column == "fbs":
        return [(0, tr("fbs_no")), (1, tr("fbs_yes"))]
    if column == "restecg":
        return [(0, "Normal"), (1, "ST-T Wave Abnormality"),
                (2, "Left Ventricular Hypertrophy")]
    if column == "exang":
        return [(0, tr("no")), (1, tr("yes"))]
    if column == "slope":
        if vals and 3 in vals and 0 not in vals:
            return [(1, tr("upsloping")), (2, tr("flat")), (3, tr("downsloping"))]
        return [(0, tr("upsloping")), (1, tr("flat")), (2, tr("downsloping"))]
    if column == "ca":
        choices = vals if vals else [0, 1, 2, 3, 4]
        return [(v, f"{v} {tr('vessels')}") for v in choices]
    if column == "thal":
        if vals and (6 in vals or 7 in vals):
            return [(3, tr("normal")), (6, tr("fixed")), (7, tr("reversible"))]
        return [(0, tr("unknown")), (1, tr("normal")), (2, tr("fixed")), (3, tr("reversible"))]
    return None

numeric_defaults = {
    "age": (52, 1, 100, 1),
    "trestbps": (130, 60, 250, 1),
    "chol": (240, 80, 700, 1),
    "thalach": (150, 50, 250, 1),
    "oldpeak": (1.0, 0.0, 10.0, 0.1),
}

# ---------------------------- Sidebar ----------------------------
with st.sidebar:
    st.markdown("## Overview")
    st.caption("HEART DISEASE ANALYTICS" if lang == "English" else "تحليلات أمراض القلب")
    page_labels = [tr("prediction"), tr("dashboard"), tr("about")]
    page = st.radio(tr("navigate"), page_labels, label_visibility="collapsed")
    st.divider()
    st.markdown(f"**{tr('selected_model')}**")
    st.markdown(f"### {metadata.get('best_model', 'Not available')}")
    st.caption(tr("chosen_model"))
    st.divider()
    st.markdown('<p class="small-muted">Dark Neon Edition • v2.0</p>', unsafe_allow_html=True)

# ---------------------------- Prediction page ----------------------------
if page == tr("prediction"):
    st.markdown(f'<div class="section-title">{tr("patient_info")}</div>', unsafe_allow_html=True)
    st.markdown(f'<p class="small-muted">{tr("patient_hint")}</p>', unsafe_allow_html=True)
    values = {}

    with st.form("prediction_form", clear_on_submit=False):
        columns = st.columns(3)
        for i, feature in enumerate(features):
            with columns[i % 3]:
                label = tr(feature) if feature in TRANSLATIONS[lang] else feature.replace("_", " ").title()
                options = category_options(feature)
                if options:
                    codes = [item[0] for item in options]
                    labels = {code: title for code, title in options}
                    default_code = metadata.get("category_defaults", {}).get(feature, codes[0])
                    if default_code not in codes:
                        default_code = codes[0]
                    selected = st.selectbox(
                        label, options=codes, index=codes.index(default_code),
                        format_func=lambda code, mapping=labels: mapping[code],
                        key=f"input_{feature}",
                    )
                    values[feature] = selected
                elif feature in numeric_defaults:
                    default, low, high, step = numeric_defaults[feature]
                    if feature == "oldpeak":
                        values[feature] = st.number_input(
                            label, min_value=float(low), max_value=float(high),
                            value=float(default), step=float(step), key=f"input_{feature}"
                        )
                    else:
                        values[feature] = st.number_input(
                            label, min_value=int(low), max_value=int(high),
                            value=int(default), step=int(step), key=f"input_{feature}"
                        )
                else:
                    values[feature] = st.number_input(
                        label, value=0.0, step=1.0, key=f"input_{feature}"
                    )

        submitted = st.form_submit_button(tr("predict"), use_container_width=True)

    if submitted:
        try:
            patient = pd.DataFrame([values], columns=features)
            for col in patient.columns:
                patient[col] = pd.to_numeric(patient[col], errors="coerce")
            if patient.isna().any().any():
                st.error(tr("valid_values"))
            else:
                prediction = int(model.predict(patient)[0])
                probability = (
                    float(model.predict_proba(patient)[0, 1])
                    if hasattr(model, "predict_proba") else None
                )
                st.markdown(f'<div class="section-title">{tr("prediction_result")}</div>', unsafe_allow_html=True)
                if prediction == 1:
                    st.markdown(
                        f'<div class="result-alert"><b>{tr("positive_result")}</b>'
                        '<br><span class="small-muted">{tr("positive_desc")}</span></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="result-good"><b>{tr("negative_result")}</b>'
                        '<br><span class="small-muted">{tr("negative_desc")}</span></div>',
                        unsafe_allow_html=True,
                    )
                if probability is not None:
                    st.metric(tr("probability"), f"{probability:.1%}")
                    st.progress(max(0.0, min(1.0, probability)))
                    st.caption(tr("probability_note"))
        except Exception as exc:
            st.error(f"{tr('prediction_error')}: {exc}")

# ---------------------------- Dashboard page ----------------------------
elif page == tr("dashboard"):
    st.markdown(f'<div class="section-title">{tr("dashboard_title")}</div>', unsafe_allow_html=True)
    if not SCORES_PATH.exists():
        st.info(tr("no_scores"))
    else:
        scores = pd.read_csv(SCORES_PATH)
        metric_cols = [c for c in ["accuracy", "precision", "recall", "f1", "roc_auc"] if c in scores.columns]
        best_row = scores[scores["model"] == metadata.get("best_model")]
        if best_row.empty:
            best_row = scores.iloc[[0]]
        best = best_row.iloc[0]

        kpis = st.columns(4)
        for col, metric, title in zip(
            kpis,
            ["accuracy", "precision", "recall", "f1"],
            [tr("accuracy"), tr("precision"), tr("recall"), tr("f1")],
        ):
            if metric in best.index:
                with col:
                    st.markdown(
                        f'<div class="kpi"><div class="kpi-label">{title} • {tr("best_model")}</div>'
                        f'<div class="kpi-value">{best[metric]:.1%}</div>'
                        f'<div class="kpi-sub">{metadata.get("best_model", "")}</div></div>',
                        unsafe_allow_html=True,
                    )

        st.markdown(f'<div class="section-title">{tr("comparison")}</div>', unsafe_allow_html=True)
        st.dataframe(
            scores[["model"] + metric_cols].style.format({c: "{:.3f}" for c in metric_cols}),
            use_container_width=True, hide_index=True
        )

        chart_metrics = [c for c in ["accuracy", "precision", "recall", "f1"] if c in scores.columns]
        if chart_metrics:
            chart_data = scores.set_index("model")[chart_metrics]
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(f"**{tr('performance')}**")
            st.bar_chart(chart_data, y=chart_metrics, height=330)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="section-title">{tr("confusion")}</div>', unsafe_allow_html=True)
        matrix_files = sorted(VIZ_DIR.glob("confusion_matrix_*.png"))
        if matrix_files:
            matrix_cols = st.columns(min(3, len(matrix_files)))
            for index, image_path in enumerate(matrix_files):
                with matrix_cols[index % len(matrix_cols)]:
                    st.image(str(image_path), caption=image_path.stem.replace("confusion_matrix_", "").replace("_", " ").title(), use_container_width=True)
        else:
            st.info(tr("no_confusion"))

        comparison_image = VIZ_DIR / "model_comparison.png"
        if comparison_image.exists():
            st.markdown(f'<div class="section-title">{tr("overall_chart")}</div>', unsafe_allow_html=True)
            st.image(str(comparison_image), use_container_width=True)

# ---------------------------- About page ----------------------------
else:
    st.markdown(f'<div class="section-title">{tr("about_title")}</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(f"**{tr('objective')}**")
        st.write(tr("objective_text"))
        st.markdown(f"**{tr('algorithms')}**")
        st.write("- Logistic Regression\n- Decision Tree\n- K-Nearest Neighbors (KNN)")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(f"**{tr('workflow')}**")
        st.write(tr("workflow_text"))
        st.markdown(f"**{tr('selected_model')}**")
        st.write(metadata.get("best_model", "Not available"))
        st.markdown('</div>', unsafe_allow_html=True)
    st.caption(tr("important"))
