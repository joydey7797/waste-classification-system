
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.utils.class_weight import compute_class_weight


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

DATA_DIR = Path("dataset/real_world/split")
MODEL_PATH = Path("models/best_model.pth")
OUTPUT_PATH = Path("models/real_world_finetuned.pth")
HISTORY_PATH = Path("results/real_world_finetuning_history.json")

IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 15

# Small learning rates to avoid damaging pretrained features
FEATURE_LR = 0.00001
CLASSIFIER_LR = 0.0001

PATIENCE = 5
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

print("=" * 55)
print("REAL-WORLD WASTE MODEL FINE-TUNING")
print("=" * 55)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 2. IMAGE TRANSFORMATIONS
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(8),
    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10,
        saturation=0.10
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
# 3. LOAD REAL-WORLD DATASET
# ==========================================

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    DATA_DIR / "validation",
    transform=validation_transform
)

EXPECTED_CLASSES = ["dry", "wet"]

if train_dataset.classes != EXPECTED_CLASSES:
    raise ValueError(
        f"Unexpected class order: {train_dataset.classes}"
    )

if val_dataset.class_to_idx != train_dataset.class_to_idx:
    raise ValueError("Class mappings do not match!")

if len(train_dataset) == 0 or len(val_dataset) == 0:
    raise ValueError("Training or validation dataset is empty!")

print("\nClasses:", train_dataset.classes)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)


# ==========================================
# 4. LOAD EXISTING TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Original model not found: {MODEL_PATH}"
    )

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if checkpoint.get("class_names") != EXPECTED_CLASSES:
    raise ValueError("Original model class order does not match!")

model = models.mobilenet_v3_small(weights=None)

input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    len(EXPECTED_CLASSES)
)

model.load_state_dict(checkpoint["model_state_dict"])

print("\nOriginal model loaded successfully!")


# ==========================================
# 5. FREEZE AND UNFREEZE LAYERS
# ==========================================

# Freeze the entire feature extractor first
for param in model.features.parameters():
    param.requires_grad = False

# Fine-tune only the final two feature blocks
for block in model.features[-2:]:
    for param in block.parameters():
        param.requires_grad = True

# Train the classifier
for param in model.classifier.parameters():
    param.requires_grad = True

model = model.to(DEVICE)

print("Final two feature blocks: trainable")
print("Classifier: trainable")
print("Earlier feature blocks: frozen")


# ==========================================
# 6. LOSS AND OPTIMIZER
# ==========================================

targets = np.array(train_dataset.targets)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array([0, 1]),
    y=targets
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

feature_parameters = [
    p for p in model.features.parameters()
    if p.requires_grad
]

classifier_parameters = [
    p for p in model.classifier.parameters()
    if p.requires_grad
]

optimizer = torch.optim.AdamW([
    {
        "params": feature_parameters,
        "lr": FEATURE_LR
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
# 7. TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    # Keep frozen feature blocks in evaluation mode
    for block in model.features[:-2]:
        block.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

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
# 8. VALIDATION FUNCTION
# ==========================================

def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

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
# 9. FINE-TUNING LOOP
# ==========================================

history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

best_val_loss = float("inf")
best_state = None
epochs_without_improvement = 0

print("\nStarting fine-tuning...")
print("=" * 55)

for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch()
    val_loss, val_acc = validate()

    scheduler.step(val_loss)

    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_acc)

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_acc * 100:.2f}%"
    )
    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_acc * 100:.2f}%"
    )

    print(
        "Feature LR:", optimizer.param_groups[0]["lr"],
        "| Classifier LR:", optimizer.param_groups[1]["lr"]
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": best_state,
                "class_names": train_dataset.classes,
                "image_size": IMAGE_SIZE,
                "architecture": "mobilenet_v3_small"
            },
            OUTPUT_PATH
        )

        print("Best fine-tuned model saved!")

    else:
        epochs_without_improvement += 1
        print(
            "No validation-loss improvement:",
            epochs_without_improvement
        )

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# ==========================================
# 10. SAVE TRAINING HISTORY
# ==========================================

with open(HISTORY_PATH, "w") as file:
    json.dump(history, file, indent=4)

print("\n" + "=" * 55)
print("FINE-TUNING COMPLETED")
print("=" * 55)

print("Best validation loss:", round(best_val_loss, 4))
print("New model:", OUTPUT_PATH)
print("History:", HISTORY_PATH)

print("\nOriginal model remains unchanged:", MODEL_PATH)
