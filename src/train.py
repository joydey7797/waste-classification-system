
import os
import random
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import MobileNet_V3_Small_Weights


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

DATA_DIR = Path("dataset/split")
MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 0.001

NUM_WORKERS = 0  # Safe default for Windows

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 50)
print("WASTE CLASSIFICATION - MOBILENETV3 SMALL")
print("=" * 50)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU Memory:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB"
    )


# ==========================================
# 2. IMAGE TRANSFORMATIONS
# ==========================================

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.8, 1.0)
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

validation_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 3. LOAD DATASET
# ==========================================

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

validation_dataset = datasets.ImageFolder(
    DATA_DIR / "validation",
    transform=validation_transform
)

print("\nClasses:", train_dataset.classes)
print("Class mapping:", train_dataset.class_to_idx)

if train_dataset.class_to_idx != validation_dataset.class_to_idx:
    raise ValueError("Training and validation class mappings differ!")

if len(train_dataset) == 0 or len(validation_dataset) == 0:
    raise ValueError("Training or validation dataset is empty!")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(validation_dataset))


# ==========================================
# 4. LOAD MOBILENETV3 SMALL
# ==========================================

print("\nLoading pretrained MobileNetV3Small...")

weights = MobileNet_V3_Small_Weights.DEFAULT

model = models.mobilenet_v3_small(weights=weights)

# Freeze pretrained feature extractor
for param in model.features.parameters():
    param.requires_grad = False

# Replace final classification layer
input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    len(train_dataset.classes)
)

model = model.to(DEVICE)

print("MobileNetV3Small loaded successfully!")

import gc

gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()

    print("\nGPU Memory Status:")
    print(
        "Allocated:",
        round(torch.cuda.memory_allocated(0) / 1024**3, 2),
        "GB"
    )
    print(
        "Reserved:",
        round(torch.cuda.memory_reserved(0) / 1024**3, 2),
        "GB"
    )

# ==========================================
# 5. LOSS, OPTIMIZER AND MIXED PRECISION
# ==========================================

# Account for the difference in dry/wet image counts
class_counts = np.bincount(train_dataset.targets)

class_weights = len(train_dataset) / (
    len(class_counts) * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)


# ==========================================
# 6. TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader):

    model.train()
    model.features.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ==========================================
# 7. VALIDATION FUNCTION
# ==========================================

def validate(model, loader):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ==========================================
# 8. TRAINING LOOP
# ==========================================

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

best_accuracy = 0.0
best_state = None

print("\nStarting training...")
print("=" * 50)

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader
    )

    val_loss, val_accuracy = validate(
        model,
        validation_loader
    )

    scheduler.step(val_accuracy)

    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_accuracy)

    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_accuracy)

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy * 100:.2f}%"
    )

    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy * 100:.2f}%"
    )

    print(
        "Learning Rate:",
        optimizer.param_groups[0]["lr"]
    )

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        best_state = copy.deepcopy(model.state_dict())

        torch.save(
            {
                "model_state_dict": best_state,
                "class_names": train_dataset.classes,
                "image_size": IMAGE_SIZE,
                "architecture": "mobilenet_v3_small"
            },
            MODEL_DIR / "best_model.pth"
        )

        print("Best model saved!")


# ==========================================
# 9. SAVE TRAINING HISTORY
# ==========================================

with open(
    RESULT_DIR / "training_history.json",
    "w"
) as file:

    json.dump(history, file, indent=4)


# ==========================================
# 10. PLOT TRAINING RESULTS
# ==========================================

epochs_range = range(1, len(history["train_loss"]) + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    epochs_range,
    history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    epochs_range,
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)


plt.subplot(1, 2, 2)

plt.plot(
    epochs_range,
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    epochs_range,
    history["val_loss"],
    label="Validation Loss"
)

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "training_curves.png",
    dpi=300
)

plt.show()


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 50)
print("TRAINING COMPLETED")
print("=" * 50)

print(f"Best Validation Accuracy: {best_accuracy * 100:.2f}%")

print("Best model:", MODEL_DIR / "best_model.pth")
print("Training curves:", RESULT_DIR / "training_curves.png")
print("History:", RESULT_DIR / "training_history.json")
