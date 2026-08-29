"""
Smart Belt Conveyor Project — Computer Vision Damage Classifier
==================================================================
Trains an image classifier to detect belt/joint damage (cracks, tears,
holes, joint rupture) using TRANSFER LEARNING on a pretrained ResNet18.

WHY TRANSFER LEARNING (not training a CNN from scratch)?
Training from scratch typically needs 50,000+ labeled images to learn
good visual features. Transfer learning reuses a ResNet18 already
trained on 1.4 million general images (ImageNet) -- it already knows
edges, textures, and shapes. We only fine-tune it to recognize OUR
specific classes, which works well with just a few hundred images.
This is the standard, industry-credible approach for small industrial
defect datasets, and is what your report should describe.

EXPECTED FOLDER STRUCTURE (ImageFolder format):
    <data_dir>/
        train/
            Healthy/   *.jpg
            Damaged/   *.jpg      (or more classes -- see MULTLICLASS note below)
        val/
            Healthy/   *.jpg
            Damaged/   *.jpg

HOW TO GET REAL DATA:
    1. Go to https://universe.roboflow.com/test-yfiry/conveyor-belt-damage-ucjlj
       (classes: Belt Joint, Large Hole, Large Tear, Small Hole, Small Tear)
    2. Click "Download Dataset" -> format: "Folder Structure" (classification)
       or "Multi-Label Classification" if offered.
    3. Unzip so it matches the structure above (rename/merge folders if needed).
    4. Point DATA_DIR below at that folder and re-run this script.

MULTICLASS NOTE:
    If your Roboflow export has more than 2 folders (e.g. "Belt Joint",
    "Large Tear", "Small Hole", ...), you don't need to change any code --
    this script auto-detects the number of classes from your folder names.

Usage:
    python3 train_cv_model.py --data_dir placeholder_data --epochs 10
"""

import argparse
import os
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt


def get_dataloaders(data_dir, batch_size=16, img_size=224):
    """Loads train/val folders with augmentation (train) and plain resize (val)."""
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),  # simulates mine dust/lighting variation
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # ImageNet stats
    ])
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transform)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, train_ds.classes


def build_model(num_classes):
    """Loads pretrained ResNet18 and replaces the final layer for our classes."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze early layers (they already know generic edges/textures) --
    # only fine-tune the last block + new classifier head. This trains
    # faster and needs less data than fine-tuning the whole network.
    for name, param in model.named_parameters():
        if "layer4" not in name and "fc" not in name:
            param.requires_grad = False

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model


def train(model, train_loader, val_loader, device, epochs=10, lr=1e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        start = time.time()
        # ---- train phase ----
        model.train()
        running_loss, running_correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            running_correct += (outputs.argmax(1) == labels).sum().item()
            total += imgs.size(0)

        train_loss = running_loss / total
        train_acc = running_correct / total

        # ---- validation phase ----
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += imgs.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

        elapsed = time.time() - start
        print(f"Epoch {epoch+1:>2}/{epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} | {elapsed:.1f}s")

    model.load_state_dict(best_weights)
    print(f"\nBest validation accuracy: {best_acc:.3f}")
    return model, history


def plot_history(history, out_path="cv_training_history.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"Saved training curves to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="placeholder_data",
                         help="Path to dataset folder with train/ and val/ subfolders")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(
            f"'{args.data_dir}' not found. Run generate_placeholder_images.py first to test the "
            f"pipeline, or point --data_dir at your real Roboflow dataset folder."
        )

    print(f"Loading data from: {args.data_dir}")
    train_loader, val_loader, class_names = get_dataloaders(args.data_dir, batch_size=args.batch_size)
    print(f"Classes detected: {class_names}")
    print(f"Train images: {len(train_loader.dataset)} | Val images: {len(val_loader.dataset)}")

    model = build_model(num_classes=len(class_names)).to(device)

    print(f"\nStarting training for {args.epochs} epochs...\n")
    model, history = train(model, train_loader, val_loader, device, epochs=args.epochs, lr=args.lr)

    plot_history(history)

    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
    }, "cv_belt_damage_model.pt")
    print("\nSaved trained model to cv_belt_damage_model.pt")
    print("This file contains both the model weights and class name mapping,")
    print("ready to be loaded for inference in the dashboard.")


if __name__ == "__main__":
    main()
