"""Evaluate MultinomialNB and Logistic Regression and save report figures."""

from pathlib import Path

import joblib
import csv
import struct
import zlib
from urllib.request import urlopen
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


BASE_DIR = Path(__file__).resolve().parent
DATA_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
    "master/data/sms.tsv"
)
THRESHOLD = 0.3
RANDOM_STATE = 42


def main():
    with urlopen(DATA_URL) as response:
        rows = list(csv.reader(response.read().decode("utf-8").splitlines(), delimiter="\t"))
    rows = [(row[0], row[1]) for row in rows if len(row) >= 2 and row[0] in {"ham", "spam"}]
    texts = [text for _, text in rows]
    y = [1 if label == "spam" else 0 for label, _ in rows]
    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    nb = MultinomialNB().fit(X_train_tfidf, y_train)
    logistic = LogisticRegression(max_iter=1000).fit(X_train_tfidf, y_train)
    models = {"Naive Bayes": nb, "Logistic Regression": logistic}

    matrices = []
    for name, model in models.items():
        probabilities = model.predict_proba(X_test_tfidf)[:, 1]
        predictions = (probabilities >= THRESHOLD).astype(int)
        print(f"\n{name} (threshold={THRESHOLD:.1f})")
        print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
        print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
        print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.4f}")
        print(f"F1:        {f1_score(y_test, predictions, zero_division=0):.4f}")
        matrices.append((name, confusion_matrix(y_test, predictions, labels=[0, 1])))
    save_confusion_png(BASE_DIR / "confusion_matrices.png", matrices)

    nb_probs = nb.predict_proba(X_test_tfidf)[:, 1]
    thresholds = [i / 100 for i in range(1, 100)]
    precisions, recalls = [], []
    for threshold in thresholds:
        predictions = (nb_probs >= threshold).astype(int)
        precisions.append(precision_score(y_test, predictions, zero_division=0))
        recalls.append(recall_score(y_test, predictions, zero_division=0))

    save_curve_png(BASE_DIR / "precision_recall_threshold.png", thresholds, precisions, recalls)

    # Keep the exact training artifacts used by the API in sync with evaluation.
    joblib.dump(nb, BASE_DIR / "spam_model.joblib")
    joblib.dump(vectorizer, BASE_DIR / "vectorizer.joblib")
    print("\nSaved confusion_matrices.png and precision_recall_threshold.png")


def _png(path, width, height, pixel):
    """Write a small RGB PNG without depending on plotting packages."""
    raw = b"".join(b"\0" + b"".join(bytes(pixel(x, y)) for x in range(width)) for y in range(height))

    def chunk(kind, data):
        payload = kind + data
        return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload) & 0xffffffff)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def save_confusion_png(path, matrices):
    width, height = 900, 430
    background, grid, ink = (250, 251, 253), (224, 230, 239), (40, 56, 78)
    blocks = []
    name_bars = []
    for i, (name, matrix) in enumerate(matrices):
        x0, y0 = 125 + i * 420, 105
        vmax = max(1, int(matrix.max()))
        blocks.append((x0, y0, matrix, vmax))
        name_bars.append((x0 - 25, y0 - 55, x0 + 220, y0 - 40, name))

    def pixel(x, y):
        color = background
        for x0, y0, x1, y1, name in name_bars:
            if x0 <= x < x1 and y0 <= y < y1:
                if _glyph(name[(x - x0) // 9], (x - x0) % 9, y - y0):
                    color = ink
        for x0, y0, matrix, vmax in blocks:
            if x0 <= x < x0 + 260 and y0 <= y < y0 + 260:
                row, col = (y - y0) // 130, (x - x0) // 130
                value = matrix[row, col]
                shade = int(245 - (value / vmax) * 110)
                color = (shade - 12, shade - 4, min(255, shade + 12))
                if (x - x0) % 130 < 3 or (y - y0) % 130 < 3:
                    color = grid
        return color

    _png(path, width, height, pixel)
    print("Confusion matrices (rows=true ham/spam, columns=predicted ham/spam):")
    for name, matrix in matrices:
        print(f"{name}:\n{matrix}")


def save_curve_png(path, thresholds, precisions, recalls):
    width, height = 900, 540
    left, top, plot_w, plot_h = 80, 55, 770, 410
    white, grid, blue, red, dark = (255, 255, 255), (228, 233, 241), (37, 99, 235), (225, 29, 72), (71, 85, 105)
    precision_points = [(left + int(t * plot_w), top + int((1-v) * plot_h)) for t, v in zip(thresholds, precisions)]
    recall_points = [(left + int(t * plot_w), top + int((1-v) * plot_h)) for t, v in zip(thresholds, recalls)]
    def point_series(points, x, y):
        return any((x-px)**2 + (y-py)**2 <= 7**2 for px, py in points) or any(
            _near_segment(x, y, a, b, 2.4) for a, b in zip(points, points[1:])
        )
    def pixel(x, y):
        color = white
        if x == left or y == top + plot_h:
            color = dark
        if left <= x <= left + plot_w and top <= y <= top + plot_h and (x-left) % (plot_w//10) == 0:
            color = grid
        if left <= x <= left + plot_w and (y-top) % (plot_h//5) == 0:
            color = grid
        if abs(x - (left + int(THRESHOLD * plot_w))) <= 1:
            color = (150, 158, 173)
        if point_series(precision_points, x, y): color = blue
        if point_series(recall_points, x, y): color = red
        if 340 <= y <= 362 and 360 <= x <= 485:
            color = blue if x < 408 else red
        return color
    _png(path, width, height, pixel)


def _near_segment(x, y, a, b, distance):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = max(0, min(1, ((x-a[0])*dx + (y-a[1])*dy) / length2)) if length2 else 0
    return (x - (a[0]+t*dx))**2 + (y - (a[1]+t*dy))**2 <= distance**2


_FONT = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "N": ("10001", "11001", "10101", "10101", "10011", "10011", "10001"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "a": ("00000", "01110", "00001", "01111", "10001", "10011", "01101"),
    "c": ("00000", "01111", "10000", "10000", "10000", "10000", "01111"),
    "e": ("00000", "01110", "10001", "11111", "10000", "10000", "01110"),
    "g": ("00000", "01111", "10001", "10001", "01111", "00001", "01110"),
    "i": ("00100", "00000", "01100", "00100", "00100", "00100", "01110"),
    "m": ("00000", "11010", "10101", "10101", "10101", "10101", "10101"),
    "n": ("00000", "11110", "10001", "10001", "10001", "10001", "10001"),
    "o": ("00000", "01110", "10001", "10001", "10001", "10001", "01110"),
    "p": ("00000", "11110", "10001", "10001", "11110", "10000", "10000"),
    "r": ("00000", "10110", "11001", "10000", "10000", "10000", "10000"),
    "t": ("00100", "00100", "11111", "00100", "00100", "00101", "00010"),
    "u": ("00000", "10001", "10001", "10001", "10001", "10011", "01101"),
    "y": ("00000", "10001", "10001", "10001", "01111", "00001", "01110"),
    " ": ("00000",) * 7,
}


def _glyph(character, x, y):
    if x >= 45 or y >= 15:
        return False
    row, column = y // 2, x // 2
    return row < 7 and column < 5 and _FONT.get(character, _FONT[" "])[row][column] == "1"


if __name__ == "__main__":
    main()
