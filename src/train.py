
import os
import random
import copy
import json
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms, models


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

DATA_DIR = Path("dataset/split")
CORRECTION_DIR = Path("dataset/correction_split")

MODEL_DIR = Path("models")
RESULT_DIR = Path("results")

SOURCE_MODEL = MODEL_DIR / "real_world_finetuned.pth"
OUTPUT_MODEL = MODEL_DIR / "real_world_corrected.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 12

# Conservative learning rates for fine-tuning
BACKBONE_LR = 0.00001
CLASSIFIER_LR = 0.00005

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 55)
print("WASTE CLASSIFIER - REAL-WORLD CORRECTION FINE-TUNING")
print("=" * 55)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. TRANSFORMATIONS
# ==========================================

normalization = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.85, 1.0)
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(8),
    transforms.ColorJitter(
        brightness=0.12,
        contrast=0.12,
        saturation=0.10
    ),
    transforms.ToTensor(),
    normalization
])

validation_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    normalization
])


# ==========================================
# 3. LOAD ORIGINAL DATASET
# ==========================================

train_original = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

val_original = datasets.ImageFolder(
    DATA_DIR / "validation",
    transform=validation_transform
)

print("\nOriginal classes:", train_original.classes)
print("Class mapping:", train_original.class_to_idx)

EXPECTED_CLASSES = ["dry", "wet"]

if train_original.classes != EXPECTED_CLASSES:
    raise ValueError(
        f"Expected classes {EXPECTED_CLASSES}, "
        f"but found {train_original.classes}"
    )

if val_original.class_to_idx != train_original.class_to_idx:
    raise ValueError("Original train/validation mappings differ!")

if len(train_original) == 0 or len(val_original) == 0:
    raise ValueError("Original dataset is empty!")


# ==========================================
# 4. LOAD CORRECTION IMAGES
# ==========================================

correction_train = datasets.ImageFolder(
    CORRECTION_DIR / "train",
    transform=train_transform
)

correction_val = datasets.ImageFolder(
    CORRECTION_DIR / "val",
    transform=validation_transform
)

if correction_train.classes != ["dry"]:
    raise ValueError(
        "Correction training folder must contain only a 'dry' folder."
    )

if correction_val.classes != ["dry"]:
    raise ValueError(
        "Correction validation folder must contain only a 'dry' folder."
    )

# ImageFolder assigns dry = 0.
# Original dataset also uses dry = 0, wet = 1.

train_dataset = ConcatDataset([
    train_original,
    correction_train
])

validation_dataset = ConcatDataset([
    val_original,
    correction_val
])

# Build combined labels for class balancing.
combined_targets = (
    list(train_original.targets) +
    list(correction_train.targets)
)

class_counts = np.bincount(
    combined_targets,
    minlength=2
)

print("\nOriginal training images:", len(train_original))
print("New DRY training images:", len(correction_train))
print("Combined training images:", len(train_dataset))

print("\nOriginal validation images:", len(val_original))
print("New DRY validation images:", len(correction_val))
print("Combined validation images:", len(validation_dataset))

print("\nCombined class counts:")
print("DRY:", int(class_counts[0]))
print("WET:", int(class_counts[1]))

if len(correction_train) == 0 or len(correction_val) == 0:
    raise ValueError("Correction dataset is empty!")

if len(class_counts) != 2 or np.any(class_counts == 0):
    raise ValueError("Both DRY and WET classes must have training images.")


# ==========================================
# 5. DATA LOADERS
# ==========================================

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


# ==========================================
# 6. LOAD EXISTING MOBILENET CHECKPOINT
# ==========================================

print("\nLoading existing fine-tuned model...")

if not SOURCE_MODEL.exists():
    raise FileNotFoundError(
        f"Existing checkpoint not found: {SOURCE_MODEL}"
    )

checkpoint = torch.load(
    SOURCE_MODEL,
    map_location="cpu",
    weights_only=False
)

if "class_names" not in checkpoint:
    raise ValueError("Checkpoint has no class_names information.")

if checkpoint["class_names"] != EXPECTED_CLASSES:
    raise ValueError(
        f"Checkpoint classes are {checkpoint['class_names']}, "
        f"expected {EXPECTED_CLASSES}"
    )

if "model_state_dict" not in checkpoint:
    raise ValueError("Checkpoint has no model_state_dict.")

model = models.mobilenet_v3_small(weights=None)

input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    len(EXPECTED_CLASSES)
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(DEVICE)

print("Existing DRY/WET model loaded successfully!")


# ==========================================
# 7. FREEZE MOST FEATURES
# ==========================================

for param in model.features.parameters():
    param.requires_grad = False

# Fine-tune only the final two feature blocks.
for block in list(model.features.children())[-2:]:
    for param in block.parameters():
        param.requires_grad = True

# Train the classification head.
for param in model.classifier.parameters():
    param.requires_grad = True


# ==========================================
# 8. LOSS AND OPTIMIZER
# ==========================================

class_weights = len(combined_targets) / (
    2 * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

backbone_parameters = [
    p for p in model.features.parameters()
    if p.requires_grad
]

classifier_parameters = [
    p for p in model.classifier.parameters()
    if p.requires_grad
]

optimizer = torch.optim.AdamW([
    {
        "params": backbone_parameters,
        "lr": BACKBONE_LR
    },
    {
        "params": classifier_parameters,
        "lr": CLASSIFIER_LR
    }
], weight_decay=0.0001)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)


# ==========================================
# 9. TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    # Keep the earlier feature blocks frozen.
    for block in model.features.children():
        block.eval()

    # Allow the final two feature blocks to train.
    for block in list(model.features.children())[-2:]:
        block.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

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

    return running_loss / total, correct / total


# ==========================================
# 10. VALIDATION FUNCTION
# ==========================================

def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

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

    return running_loss / total, correct / total


# ==========================================
# 11. TRAINING LOOP
# ==========================================

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

best_val_loss = float("inf")
best_state = None

print("\nStarting correction fine-tuning...")
print("=" * 55)

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate()

    scheduler.step(val_loss)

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
        "Backbone LR:",
        optimizer.param_groups[0]["lr"]
    )

    print(
        "Classifier LR:",
        optimizer.param_groups[1]["lr"]
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())

        torch.save(
            {
                "model_state_dict": best_state,
                "class_names": EXPECTED_CLASSES,
                "image_size": IMAGE_SIZE,
                "architecture": "mobilenet_v3_small"
            },
            OUTPUT_MODEL
        )

        print("Best corrected model saved!")


# ==========================================
# 12. SAVE TRAINING HISTORY
# ==========================================

with open(
    RESULT_DIR / "correction_training_history.json",
    "w"
) as file:

    json.dump(history, file, indent=4)


# ==========================================
# 13. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("CORRECTION FINE-TUNING COMPLETED")
print("=" * 55)

print("Best validation loss:", round(best_val_loss, 4))
print("Corrected model:", OUTPUT_MODEL)
print("Original model preserved:", SOURCE_MODEL)
print("Training history:",
      RESULT_DIR / "correction_training_history.json")
