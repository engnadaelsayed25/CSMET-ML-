"""تصنيف صورة واحدة أو فولدر صور بالموديل المدرّب.

python predict.py --image test.jpg
python predict.py --image folder_of_images/
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    classes = ckpt["classes"]
    model = models.resnet18()
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(classes)))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), classes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--model", default="outputs/best_model.pt")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(args.model, device)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    path = Path(args.image)
    files = [f for f in sorted(path.iterdir()) if f.suffix.lower() in EXT] if path.is_dir() else [path]
    for f in files:
        x = tf(Image.open(f).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), 1)[0]
        top = probs.argmax().item()
        print(f"{f.name}: {classes[top]} ({probs[top]:.1%})")


if __name__ == "__main__":
    main()