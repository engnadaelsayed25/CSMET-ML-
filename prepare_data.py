"""يجهّز فولدر data/ من داتاسيت Kaggle + صور e-waste بتاعتك.

الخطوات:
1) نزّل الداتاسيت وفك الضغط (هيطلع فولدر اسمه DATASET فيه TRAIN و TEST، وكل واحد فيه O و R)
2) حط صور الـe-waste في فولدر لوحده (مثلًا my_ewaste/)
3) شغّل:
   python prepare_data.py --kaggle_dir path/to/DATASET --ewaste_dir my_ewaste

الناتج:
data/organic/  data/recyclable/  data/e-waste/
"""
import argparse
import hashlib
import shutil
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FOLDER_TO_CLASS = {"O": "organic", "R": "recyclable"}


def copy_images(files, dest, prefix):
    dest.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        shutil.copy2(f, dest / f"{prefix}_{i:06d}{f.suffix.lower()}")
    return len(files)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kaggle_dir", required=True)
    p.add_argument("--ewaste_dir", default=None)
    p.add_argument("--out", default="data")
    args = p.parse_args()

    out = Path(args.out)
    root = Path(args.kaggle_dir)

    # بندوّر على أي فولدر اسمه O أو R (TRAIN و TEST بيتدمجوا، والتقسيم بيحصل في train.py)
    for folder, cls in FOLDER_TO_CLASS.items():
        files = []
        for d in root.rglob(folder):
            if d.is_dir():
                files += [f for f in d.iterdir() if f.suffix.lower() in EXT]
        # حذف الصور المكررة (نفس المحتوى) عشان ماتتكررش بين train و test
        unique, seen = [], set()
        for f in sorted(files):
            h = hashlib.md5(f.read_bytes()).hexdigest()
            if h not in seen:
                seen.add(h)
                unique.append(f)
        print(f"{cls}: removed {len(files) - len(unique)} duplicates")
        n = copy_images(unique, out / cls, cls[:3])
        print(f"{cls}: {n} images")

    if args.ewaste_dir:
        files = sorted(f for f in Path(args.ewaste_dir).iterdir() if f.suffix.lower() in EXT)
        n = copy_images(files, out / "e-waste", "ewaste")
        print(f"e-waste: {n} images")
        if n < 300:
            print("تنبيه: عدد صور e-waste قليل، زوّدها (300+ يفضّل) عشان الموديل يتعلمها كويس.")


if __name__ == "__main__":
    main()