# src/split_dataset.py
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil, random, os

random.seed(42)
raw = Path("data/raw")
dst = Path("data/split")
dst.mkdir(exist_ok=True)

for label in raw.iterdir():
    if not label.is_dir():
        continue
    imgs = list(label.glob("*.jpg"))
    train, test = train_test_split(imgs, test_size=0.30, random_state=42)
    val, test = train_test_split(test, test_size=0.50, random_state=42)

    for split, split_name in [(train, "train"), (val, "val"), (test, "test")]:
        dest_dir = dst / split_name / label.name
        dest_dir.mkdir(parents=True, exist_ok=True)
        for img in split:
            shutil.copy(img, dest_dir / img.name)
