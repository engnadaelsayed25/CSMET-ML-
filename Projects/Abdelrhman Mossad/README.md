# ♻️ مصنّف المخلفات الذكي

مشروع Machine Learning لتصنيف صور المخلفات إلى 6 أصناف: كرتون، زجاج، معدن، ورق، بلاستيك، ومخلفات غير قابلة لإعادة التدوير.
الواجهة بـ Streamlit والموديل شبكة CNN (EfficientNet-B0) اتدربت على داتا TrashNet.
كل حاجة شغالة على جهازك بدون إنترنت بعد التنصيب.

## التشغيل على Windows (PowerShell)

افتح PowerShell في فولدر المشروع (بعد فك الضغط)، ونفّذ الأوامر دي بالترتيب:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

بعد آخر أمر، المتصفح هيفتح لوحده على `http://localhost:8501`.
لو المتصفح مفتحش، افتح اللينك بإيدك.

### لو ظهرلك خطأ في تفعيل البيئة (Activate.ps1)

ده إعداد أمان في ويندوز، ونفّذ السطر ده مرة واحدة في نفس نافذة PowerShell وبعدين كرر التفعيل:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### طريقة أسهل (بدون أوامر)

دوس دبل كليك على `run_app.bat`، هو اللي هيعمل البيئة وينصّب المكتبات ويشغّل التطبيق.

### لو `py` مش موجود

استخدم `python` بدل `py` في الأوامر:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## اللي جوه المشروع

```
waste-classifier/
├─ app.py                     واجهة Streamlit (الرفع، النتيجة، نسبة الثقة، الرسمة)
├─ requirements.txt           المكتبات المطلوبة
├─ run_app.bat                تشغيل بضغطة واحدة على ويندوز
├─ model/
│  ├─ waste_model.onnx        الموديل المدرب (EfficientNet-B0 + رأس تصنيف)
│  └─ labels.json             أسماء الأصناف وألوانها وبيانات الموديل
├─ samples/                   صورة جاهزة من كل صنف للتجربة السريعة
├─ report/
│  ├─ التقرير.docx            التقرير العربي (الفكرة، الداتا، الموديل، النتائج، الحدود)
│  ├─ report.md               نفس التقرير بصيغة Markdown
│  └─ figures/                مصفوفة الالتباس وF1 لكل صنف
└─ train/
   ├─ train_model.py          سكربت التدريب الكامل (إعادة إنتاج النتائج)
   └─ requirements-train.txt  مكتبات التدريب (PyTorch)
```

## ملاحظات

- أول تشغيل بعد التنصيب بياخد وقت أطول شوية (تحميل المكتبات)، بعد كده التطبيق بيفتح في ثواني.
- لو Streamlit سألك عن الإيميل، اضغط Enter (اختياري) وهيكمل.
- إيقاف التطبيق: `Ctrl + C` في نافذة PowerShell.
- إعادة إنتاج التدريب من الصفر موضح في `train/train_model.py` (بيحمّل داتا TrashNet من الإنترنت وبيحتاج PyTorch).
