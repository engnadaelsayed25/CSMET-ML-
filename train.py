"""Waste Sorting - تدريب موديل تصنيف المخلفات (Transfer Learning بـ ResNet18).

python train.py --data_dir data --epochs 15
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_transforms():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def split_indices(n, seed=42, val=0.15, test=0.15):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test, n_val = int(n * test), int(n * val)
    return idx[n_test + n_val:], idx[n_test:n_test + n_val], idx[:n_test]


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out_dir", default="outputs")
    args = p.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    print("Device:", device)

    train_tf, eval_tf = get_transforms()
    full_train = datasets.ImageFolder(args.data_dir, transform=train_tf)
    full_eval = datasets.ImageFolder(args.data_dir, transform=eval_tf)
    classes = full_train.classes
    print("Classes:", classes, "| Images:", len(full_train))

    tr_i, va_i, te_i = split_indices(len(full_train))
    train_ds = Subset(full_train, tr_i)
    val_ds = Subset(full_eval, va_i)
    test_ds = Subset(full_eval, te_i)

    # class weights لمعالجة عدم توازن الفئات
    targets = np.array(full_train.targets)[tr_i]
    counts = np.bincount(targets, minlength=len(classes))
    w = len(targets) / (len(classes) * np.maximum(counts, 1))
    w = np.clip(w / w.mean(), 0.2, 5.0)  # منع الأوزان المتطرفة لو فئة صغيرة جدًا
    weights = torch.tensor(w, dtype=torch.float32).to(device)

    kw = dict(batch_size=args.batch_size, num_workers=2)
    train_dl = DataLoader(train_ds, shuffle=True, **kw)
    val_dl = DataLoader(val_ds, **kw)
    test_dl = DataLoader(test_ds, **kw)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(classes)))
    model.to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    best_acc = 0.0

    # المرحلة 1: تدريب الطبقة الأخيرة فقط، المرحلة 2: Fine-tuning لـ layer4
    phase1 = max(args.epochs // 3, 1)
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        if epoch == phase1:
            for param in model.layer4.parameters():
                param.requires_grad = True
            optimizer = torch.optim.Adam(
                [{"params": model.layer4.parameters(), "lr": args.lr / 10},
                 {"params": model.fc.parameters(), "lr": args.lr / 3}])
            print(">> Fine-tuning layer4")

        tl, ta = run_epoch(model, train_dl, criterion, device, optimizer)
        vl, va = run_epoch(model, val_dl, criterion, device)
        for k, v in zip(history, (ta, va, tl, vl)):
            history[k].append(v)
        print(f"Epoch {epoch+1:02d}/{args.epochs} | train acc {ta:.3f} loss {tl:.3f} | val acc {va:.3f} loss {vl:.3f}")
        if va > best_acc:
            best_acc = va
            torch.save({"model": model.state_dict(), "classes": classes}, out_dir / "best_model.pt")

    # تقييم نهائي على Test
    ckpt = torch.load(out_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_dl:
            y_pred += model(x.to(device)).argmax(1).cpu().tolist()
            y_true += y.tolist()

    report = classification_report(y_true, y_pred, target_names=classes, digits=3)
    print("\n=== Test Report ===\n", report)
    (out_dir / "report.txt").write_text(report)

    # مقاييس التقييم المطلوبة: Accuracy و F1-score
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "f1_per_class": dict(zip(classes, f1_score(y_true, y_pred, average=None).tolist())),
    }
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 (macro): {metrics['f1_macro']:.4f} | F1 (weighted): {metrics['f1_weighted']:.4f}")
    print("F1 per class:", {k: round(v, 3) for k, v in metrics["f1_per_class"].items()})
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "classes.json").write_text(json.dumps(classes))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45)
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150)

    # منحنيات التدريب
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(history["train_acc"], label="train")
    axs[0].plot(history["val_acc"], label="val")
    axs[0].set_title("Accuracy")
    axs[0].legend()
    axs[1].plot(history["train_loss"], label="train")
    axs[1].plot(history["val_loss"], label="val")
    axs[1].set_title("Loss")
    axs[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / "training_curves.png", dpi=150)
    print("Saved results in", out_dir)


if __name__ == "__main__":
    main()