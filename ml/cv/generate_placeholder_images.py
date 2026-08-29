"""
Placeholder Image Generator (FOR PIPELINE TESTING ONLY)
=========================================================
This script generates fake "belt-like" textured images -- some healthy,
some with simulated cracks/tears drawn on them -- so you can run and
verify train_cv_model.py works end-to-end BEFORE your real dataset
(from Roboflow) is ready.

*** THIS IS NOT A SUBSTITUTE FOR REAL DATA ***
Once you download the real "Conveyor Belt Damage" dataset from Roboflow,
DELETE the placeholder_data/ folder this script creates and point
train_cv_model.py at your real dataset folder instead. A model trained
only on this placeholder data will NOT generalize to real belt images --
it only proves the code runs.

Usage: python3 generate_placeholder_images.py
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import os
import random

OUT_DIR = "placeholder_data"
IMG_SIZE = 224
N_PER_CLASS = 60  # small, just enough to test the pipeline runs

random.seed(42)
np.random.seed(42)


def make_belt_background():
    """Simulate a grey/black rubber belt surface with noise texture."""
    base = np.random.normal(60, 8, (IMG_SIZE, IMG_SIZE, 3)).astype(np.uint8)
    base = np.clip(base, 0, 255)
    img = Image.fromarray(base, "RGB")
    img = img.filter(ImageFilter.GaussianBlur(1))
    # add horizontal belt lines (texture)
    draw = ImageDraw.Draw(img)
    for y in range(0, IMG_SIZE, random.randint(15, 25)):
        draw.line([(0, y), (IMG_SIZE, y)], fill=(45, 45, 45), width=1)
    return img


def add_crack(img):
    """Draw a jagged crack/tear line to simulate damage."""
    draw = ImageDraw.Draw(img)
    x, y = random.randint(20, IMG_SIZE - 20), random.randint(20, IMG_SIZE - 20)
    points = [(x, y)]
    for _ in range(random.randint(6, 12)):
        x += random.randint(-15, 15)
        y += random.randint(-15, 15)
        x, y = np.clip(x, 0, IMG_SIZE), np.clip(y, 0, IMG_SIZE)
        points.append((x, y))
    draw.line(points, fill=(10, 10, 10), width=random.randint(2, 4))
    return img


def add_hole(img):
    """Draw a dark blob to simulate a puncture/hole."""
    draw = ImageDraw.Draw(img)
    cx, cy = random.randint(40, IMG_SIZE - 40), random.randint(40, IMG_SIZE - 40)
    r = random.randint(8, 20)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(5, 5, 5))
    return img


def main():
    for split in ["train", "val"]:
        for cls in ["Healthy", "Damaged"]:
            os.makedirs(os.path.join(OUT_DIR, split, cls), exist_ok=True)

    for split, n in [("train", N_PER_CLASS), ("val", max(10, N_PER_CLASS // 4))]:
        for i in range(n):
            img = make_belt_background()
            path = os.path.join(OUT_DIR, split, "Healthy", f"healthy_{i}.jpg")
            img.save(path, quality=90)

        for i in range(n):
            img = make_belt_background()
            if random.random() < 0.5:
                img = add_crack(img)
            else:
                img = add_hole(img)
            path = os.path.join(OUT_DIR, split, "Damaged", f"damaged_{i}.jpg")
            img.save(path, quality=90)

    print(f"Placeholder dataset created at ./{OUT_DIR}/")
    print("Structure: placeholder_data/{train,val}/{Healthy,Damaged}/*.jpg")
    print("\nREMINDER: This is synthetic placeholder data for testing the")
    print("pipeline only. Replace with real Roboflow images before trusting")
    print("any results for your actual project/report.")


if __name__ == "__main__":
    main()
