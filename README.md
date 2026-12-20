# Heart Disease Classification

A complete educational machine-learning project comparing Logistic Regression, Decision Tree, and K-Nearest Neighbors (KNN) to classify the presence of heart disease from tabular health attributes.

> **Medical disclaimer:** This project is for education and demonstration only. It is not a medical device, does not provide a diagnosis, and must not be used to make treatment decisions.

## Project structure

```text
Heart_Disease_Classification/
├── dataset/
│   └── heart.csv                 # Add your Kaggle CSV here (optional if UCI download works)
├── notebooks/
│   └── heart_disease_analysis.ipynb
├── models/                       # Generated after training
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── visualizations/               # Generated after evaluation
├── app.py
├── requirements.txt
└── README.md
```

## Dataset

Recommended: UCI Heart Disease / Cleveland dataset. A Kaggle copy can be used as well. Download a CSV and place it at `dataset/heart.csv`.

The training loader also attempts to download the classic UCI Cleveland file automatically if `dataset/heart.csv` is absent and internet access is available. UCI's original target uses `0` for no disease and `1..4` for disease; the loader converts this to binary `0/1`.

For Kaggle datasets, check that the target column is named `target`, `num`, `output`, `condition`, `heart_disease`, or is the final column. The project detects common target names. Review your dataset's documentation before training because different Kaggle versions may have different columns and encodings.

## Features

- Dataset loading and target normalization.
- Missing-value imputation inside a scikit-learn Pipeline.
- Numeric scaling and categorical one-hot encoding.
- Stratified 80/20 train-test split.
- Grid-search hyperparameter tuning with cross-validation.
- Comparison using accuracy, precision, recall, F1-score, and ROC-AUC.
- Confusion matrices, classification reports, and comparison chart.
- Saved best pipeline and Streamlit prediction interface.

## Installation (Windows CMD)

1. Install Python 3.10 or newer.
2. Extract the project ZIP.
3. Open CMD inside the extracted `Heart_Disease_Classification` folder.
4. Create and activate a virtual environment:

```bat
python -m venv venv
venv\Scripts\activate
```

5. Install dependencies:

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

6. Add your CSV to `dataset\heart.csv`, or allow the UCI download fallback.
7. Train and compare models:

```bat
python -m src.train
```

8. Generate evaluation reports and plots:

```bat
python -m src.evaluate
```

9. Launch the web app:

```bat
streamlit run app.py
```

The app will open in your browser, usually at `http://localhost:8501`.

## Jupyter Notebook

Launch:

```bat
jupyter notebook
```

Open `notebooks/heart_disease_analysis.ipynb` and run the cells from top to bottom. The notebook provides EDA and calls the same project training pipeline.

## Evaluation

The actual metrics are calculated when you run training. They are saved to:

- `models/model_comparison.csv`
- `visualizations/model_comparison.png`
- `visualizations/confusion_matrix_*.png`

No accuracy values are hard-coded. The selected model is ranked by test F1-score, then recall, then accuracy. For medical screening research, false negatives and recall are especially important, but a real clinical system requires external validation, calibration, bias assessment, and clinician oversight.

## Prediction API example

After training:

```python
from src.predict import predict_patient

patient = {
    "age": 55, "sex": 1, "cp": 0, "trestbps": 130,
    "chol": 240, "fbs": 0, "restecg": 0, "thalach": 150,
    "exang": 0, "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 2
}
print(predict_patient(patient))
```

Use keys matching the feature columns in your CSV. If your CSV has different columns, update the patient dictionary accordingly.

## Important notes

- Preprocessing is fitted only on training data because it is part of the model pipeline.
- The test set is held out from hyperparameter selection.
- The dataset is small and may not represent current or diverse populations.
- The model's predicted probability is not necessarily a calibrated clinical probability.
