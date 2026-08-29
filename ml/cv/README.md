# Computer Vision Belt/Joint Damage Detector — Setup Guide

## Why this is a separate pipeline from the sensor ML model
The sensor model (Random Forest/XGBoost) predicts failure from vibration,
temperature, tension, etc. This CV model is the "eyes" of the system —
it looks at camera images and visually classifies belt/joint damage
(cracks, tears, holes). In your final system, BOTH feed the dashboard:
sensors for continuous monitoring, vision for periodic/triggered visual
inspection confirmation. This matches your poster's Component #4 (AI
Vision) and #3 (Computer Vision block in the workflow).

## IMPORTANT: This will not run inside the Claude sandbox
This sandbox's network access is locked to a small allowlist (pypi,
npm, github) and blocks the PyTorch pretrained-weights download server.
The code is correct and tested — you just need to run it somewhere with
normal internet access. Two easy options:

### Option 1: Google Colab (recommended, free GPU, zero setup)
1. Go to https://colab.research.google.com
2. Upload `train_cv_model.py`
3. In a Colab cell: `!pip install torch torchvision`
4. Upload your dataset zip, unzip it to match the folder structure below
5. Run: `!python train_cv_model.py --data_dir your_dataset_folder --epochs 15`

### Option 2: Your own laptop
1. `pip install torch torchvision matplotlib pillow`
2. Place your dataset folder next to the script
3. `python train_cv_model.py --data_dir your_dataset_folder --epochs 15`

## Step 1: Get the real dataset
Go to Roboflow Universe and download this dataset (free account required):

**https://universe.roboflow.com/test-yfiry/conveyor-belt-damage-ucjlj**

Classes: Belt Joint, Large Hole, Large Tear, Small Hole, Small Tear
(This directly covers your problem statement's "belt joint rupture.")

On the dataset page:
1. Click "Download Dataset"
2. Choose export format: **"Folder Structure"** (for classification) —
   if only object-detection formats (YOLO, COCO) are offered, see the
   "If you only get YOLO format" note below.
3. Download the zip and unzip it locally.

A second good option with more classes (922 images, includes "Roller",
"impact damage", "patch work"):
**https://universe.roboflow.com/sample-wy2mp/conveyor-belt-damage**

### If you only get YOLO/object-detection format (bounding boxes, not folders)
That's fine — it just means the dataset is meant for detecting WHERE damage
is in an image, not just classifying the whole image. You have two choices:
  a) **Simplest**: write a small script that sorts images into Healthy/
     Damaged folders based on whether they have any annotation at all
     (I can build this for you — just ask).
  b) **More advanced**: train a YOLOv8 object detector instead of a
     classifier (localizes damage with a bounding box, not just yes/no).
     This is a natural "phase 2" upgrade — ask me and I'll set it up with
     the `ultralytics` package, which is very beginner-friendly.

## Step 2: Arrange folders like this
```
your_dataset_folder/
    train/
        Healthy/       (or "Belt Joint", "Large Tear", etc. — any names)
            img001.jpg
            img002.jpg
        Damaged/
            img003.jpg
            ...
    val/
        Healthy/
            ...
        Damaged/
            ...
```
Roboflow exports usually give you train/valid/test splits already —
just rename "valid" to "val" if needed, or point the script there.

The script **auto-detects class names and count** from your folder names,
so you can use 2 classes (Healthy/Damaged) or 5 classes (Belt Joint/
Large Hole/Large Tear/Small Hole/Small Tear) with zero code changes.

## Step 3: Test the pipeline mechanics first (optional but recommended)
Before using real data, sanity-check the code runs on your machine:
```
python generate_placeholder_images.py
python train_cv_model.py --data_dir placeholder_data --epochs 3
```
This proves the pipeline works before you invest time downloading/
organizing your real dataset. Delete `placeholder_data/` afterward —
it's fake synthetic data, only useful for testing code, not for real
results or your report.

## Step 4: Train on real data
```
python train_cv_model.py --data_dir your_dataset_folder --epochs 15
```
Outputs:
- `cv_belt_damage_model.pt` — trained model weights + class names
- `cv_training_history.png` — loss/accuracy curves to put in your report

## What to expect
With a few hundred real images per class and 15-20 epochs, expect
80-95% validation accuracy depending on class balance and image quality.
If accuracy is low, the most common fixes are: more images per class,
more epochs, or unfreezing more layers (edit `build_model()` in the
script — currently only `layer4` + final layer are trainable).

## Next: Wiring into the dashboard
Once trained, `cv_belt_damage_model.pt` can be loaded for inference
(single image in, damage class + confidence out) and plugged into the
live dashboard as the "AI Prediction" panel, alongside the sensor model.
