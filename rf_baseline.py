"""Random Forest كموديل مقارنة (baseline) للـCNN، بنفس تقسيم train.py.

python rf_baseline.py --data_dir data
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torchvision import datasets

from train import split_indices


def extract_features(path, size=64, bins=8):
    img = Image.open(path).convert("RGB").resize((size, size))
    arr = np.asarray(img)
    # Color histogram: 8 bins لكل قناة لون (RGB)
    hist = np.concatenate([
        np.histogram(arr[..., c], bins=bins, range=(0, 255))[0] for c in range(3)
    ]).astype(np.float32)
    hist /= hist.sum()
    # صورة رمادية مصغّرة 16x16
    gray = np.asarray(img.convert("L").resize((16, 16)), dtype=np.float32).ravel() / 255.0
    return np.concatenate([hist, gray])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--n_estimators", type=int, default=300)
    args = p.parse_args()

    ds = datasets.ImageFolder(args.data_dir)
    classes = ds.classes
    paths = [s[0] for s in ds.samples]
    y = np.array(ds.targets)

    print("Extracting features...")
    X = np.stack([extract_features(pth) for pth in paths])

    tr_i, va_i, te_i = split_indices(len(y))  # نفس تقسيم train.py
    train_i = np.concatenate([tr_i, va_i])    # RF مش محتاج validation منفصل

    rf = RandomForestClassifier(
        n_estimators=args.n_estimators, class_weight="balanced", n_jobs=-1, random_state=42
    )
    rf.fit(X[train_i], y[train_i])
    pred = rf.predict(X[te_i])

    report = classification_report(y[te_i], pred, target_names=classes, digits=3)
    print(report)
    metrics = {
        "accuracy": accuracy_score(y[te_i], pred),
        "f1_macro": f1_score(y[te_i], pred, average="macro"),
        "f1_weighted": f1_score(y[te_i], pred, average="weighted"),
    }
    print(f"Accuracy: {metrics['accuracy']:.4f} | F1 macro: {metrics['f1_macro']:.4f} | F1 weighted: {metrics['f1_weighted']:.4f}")

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    (out / "rf_report.txt").write_text(report)
    (out / "rf_metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()