"""
House Price Prediction  |  مشروع التنبؤ بأسعار العقارات
=========================================================
Machine Learning course project.

Run / التشغيل:
    python house_price_prediction.py                       # California Housing (auto-download)
    python house_price_prediction.py --csv my.csv --target price   # your own CSV

Models: Linear Regression (baseline) vs Random Forest Regressor
Metrics: MAE, RMSE, R²
"""

import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # save figures to files / حفظ الرسومات كملفات
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
OUT_DIR = "outputs"


# ---------------------------------------------------------------
# 1) Load data / تحميل البيانات
# ---------------------------------------------------------------
def load_data(csv_path, target):
    if csv_path:
        df = pd.read_csv(csv_path)
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found. Columns: {list(df.columns)}")
    else:
        from sklearn.datasets import fetch_california_housing
        df = fetch_california_housing(as_frame=True).frame
        target = "MedHouseVal"  # median house value, in units of $100,000
    return df, target


# ---------------------------------------------------------------
# 2) Explore / استكشاف البيانات (EDA)
# ---------------------------------------------------------------
def explore(df, target):
    print("\n=== Shape ===", df.shape)
    print("\n=== Missing values / القيم الناقصة ===")
    print(df.isna().sum()[df.isna().sum() > 0].to_string() or "None")
    print("\n=== Describe ===")
    print(df.describe().T.round(2).to_string())

    # Target distribution / توزيع السعر
    plt.figure(figsize=(7, 4))
    sns.histplot(df[target], bins=40, kde=True)
    plt.title("Target distribution")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/01_target_distribution.png", dpi=150)
    plt.close()

    # Correlation heatmap / مصفوفة الارتباط
    num = df.select_dtypes(include=np.number)
    plt.figure(figsize=(9, 7))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/02_correlation_heatmap.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------
# 3) Preprocessing / تجهيز البيانات
# ---------------------------------------------------------------
def build_preprocessor(X):
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),  # fill missing numbers with median
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),  # text -> numbers
    ])
    transformers = [("num", num_pipe, num_cols)]
    if cat_cols:
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers), num_cols, cat_cols


# ---------------------------------------------------------------
# 4) Evaluate / التقييم
# ---------------------------------------------------------------
def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }, pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None, help="path to your CSV (optional)")
    parser.add_argument("--target", default="price", help="target column name when using --csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    df, target = load_data(args.csv, args.target)
    df = df.drop_duplicates().dropna(subset=[target])
    explore(df, target)

    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=RANDOM_STATE
    )

    preprocessor, num_cols, cat_cols = build_preprocessor(X)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_STATE
        ),
    }

    results, fitted, preds = {}, {}, {}
    for name, reg in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", reg)])
        pipe.fit(X_train, y_train)
        metrics, pred = evaluate(pipe, X_test, y_test)
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2", n_jobs=-1).mean()
        metrics["CV_R2 (5-fold)"] = cv_r2
        results[name], fitted[name], preds[name] = metrics, pipe, pred

    res_df = pd.DataFrame(results).T.round(4)
    print("\n=== Model comparison / مقارنة النماذج ===")
    print(res_df.to_string())
    res_df.to_csv(f"{OUT_DIR}/model_comparison.csv")

    best_name = res_df["R2"].idxmax()
    best = fitted[best_name]
    print(f"\nBest model / أفضل نموذج: {best_name}")

    # Actual vs Predicted + residuals / القيم الفعلية مقابل المتوقعة
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pred = preds[best_name]
    axes[0].scatter(y_test, pred, alpha=0.3, s=10)
    lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    axes[0].plot(lims, lims, "r--")
    axes[0].set(xlabel="Actual", ylabel="Predicted", title=f"Actual vs Predicted ({best_name})")
    sns.histplot(y_test - pred, bins=40, kde=True, ax=axes[1])
    axes[1].set(xlabel="Residual (actual - predicted)", title="Residuals")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/03_actual_vs_predicted.png", dpi=150)
    plt.close()

    # Feature importance (Random Forest) / أهم الخصائص تأثيرًا على السعر
    rf_pipe = fitted["Random Forest"]
    names = rf_pipe.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]
    imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=names)
    imp = imp.sort_values(ascending=False)
    imp.to_csv(f"{OUT_DIR}/feature_importance.csv", header=["importance"])
    print("\n=== Top features / أهم الخصائص ===")
    print(imp.head(8).round(4).to_string())
    plt.figure(figsize=(8, 5))
    imp.head(12)[::-1].plot(kind="barh")
    plt.title("Feature importance (Random Forest)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/04_feature_importance.png", dpi=150)
    plt.close()

    # Linear regression coefficients / معاملات الانحدار الخطي
    lin = fitted["Linear Regression"]
    coefs = pd.Series(lin.named_steps["model"].coef_,
                      index=[n.split("__", 1)[-1] for n in lin.named_steps["prep"].get_feature_names_out()])
    coefs.sort_values(key=abs, ascending=False).to_csv(f"{OUT_DIR}/linear_coefficients.csv", header=["coef"])

    # Save best model + metadata for the app / حفظ النموذج
    joblib.dump(best, f"{OUT_DIR}/best_model.joblib")
    meta = {
        "target": target,
        "best_model": best_name,
        "numeric": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                        "median": float(X[c].median())} for c in num_cols},
        "categorical": {c: sorted(X[c].dropna().astype(str).unique().tolist()) for c in cat_cols},
        "columns_order": X.columns.tolist(),
    }
    with open(f"{OUT_DIR}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Files saved in ./{OUT_DIR}/  |  تم الحفظ في مجلد {OUT_DIR}")


if __name__ == "__main__":
    main()
