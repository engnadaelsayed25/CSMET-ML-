# مشروع التنبؤ بأسعار العقارات | House Price Prediction

مشروع لمادة Machine Learning: موديل يتوقع سعر العقار من خصائصه (المساحة، الموقع، عدد الغرف... إلخ) ويدرس أكتر الخصائص تأثيرًا على السعر.

## الملفات
| الملف | الوظيفة |
|---|---|
| `house_price_prediction.py` | الكود الأساسي: تحميل البيانات، استكشاف، تجهيز، تدريب، تقييم، رسومات، حفظ الموديل |
| `app.py` | واجهة Streamlit بسيطة لتجربة الموديل |
| `requirements.txt` | المكتبات المطلوبة |

## التشغيل
```bash
pip install -r requirements.txt
python house_price_prediction.py        # بيحمّل California Housing تلقائيًا (محتاج إنترنت)
streamlit run app.py                    # الواجهة (بعد تشغيل الخطوة اللي فوق)
```
لو عايز تستخدم بيانات تانية (مثلاً عقارات مصرية من Kaggle):
```bash
python house_price_prediction.py --csv data.csv --target price
```
الكود بيتعامل لوحده مع القيم الناقصة والأعمدة النصية (زي اسم الحي).

## خطوات المشروع (للتقرير)
1. **البيانات:** California Housing (20,640 صف، 8 خصائص، الهدف `MedHouseVal` = متوسط سعر المنزل بوحدة 100 ألف دولار).
2. **الاستكشاف (EDA):** توزيع السعر + مصفوفة الارتباط.
3. **التجهيز:** ملء القيم الناقصة بالوسيط، StandardScaler للأرقام، One-Hot Encoding للنصوص.
4. **التقسيم:** 80% تدريب / 20% اختبار (`random_state=42`).
5. **النماذج:** Linear Regression كـ baseline، وRandom Forest Regressor.
6. **التقييم:** MAE وRMSE وR² على بيانات الاختبار، وCross-Validation (5-fold) على R².
7. **التحليل:** Feature Importance من الـ Random Forest، ومعاملات الـ Linear Regression، ورسم Actual vs Predicted والـ Residuals.
8. **الواجهة:** فورم يدخل فيه المستخدم الخصائص ويطلّع السعر المتوقع.

## المخرجات (في فولدر `outputs/` بعد التشغيل)
- `model_comparison.csv`: جدول مقارنة النموذجين
- `feature_importance.csv` و`linear_coefficients.csv`
- `01_target_distribution.png` و`02_correlation_heatmap.png` و`03_actual_vs_predicted.png` و`04_feature_importance.png`
- `best_model.joblib` و`meta.json` (بتستخدمهم الواجهة)

## المقاييس باختصار
- **MAE:** متوسط الخطأ المطلق (بنفس وحدة السعر).
- **RMSE:** زي MAE لكن بيعاقب الأخطاء الكبيرة أكتر.
- **R²:** نسبة التباين في السعر اللي الموديل فسّرها (كل ما قربت من 1 كان أحسن).

## ملاحظات للمناقشة
- توقّع إن Random Forest يتفوق على Linear Regression لأن العلاقة بين الموقع والسعر مش خطية.
- في California Housing السعر متقطّع عند الحد الأقصى (5.0)، وده بيأثر على الأخطاء في العقارات الغالية.
- النتيجة تقدير من الموديل مش سعر مؤكد.
