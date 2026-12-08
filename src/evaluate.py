
import json
from pathlib import Path

import torch
import matplotlib.pyplot as plt
import numpy as np

from torch import nn
from torchvision import datasets, transforms, models
from torchvision.models import mobilenet_v3_small

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Configuration
DATA_DIR = Path("dataset/split/test")
MODEL_PATH = Path("models/best_model.pth")
RESULT_DIR = Path("results")

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 50)
print("WASTE CLASSIFICATION - MODEL EVALUATION")
print("=" * 50)

print("Device:", DEVICE)

# Image transformations (same as validation)
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load test dataset
test_dataset = datasets.ImageFolder(
    root=str(DATA_DIR),
    transform=test_transform
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

class_names = test_dataset.classes

print("\nClasses:", class_names)
print("Total test images:", len(test_dataset))

# Load checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

# Rebuild MobileNetV3Small
model = mobilenet_v3_small(weights=None)

input_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(
    input_features,
    len(class_names)
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

print("\nModel loaded successfully!")

# Evaluate
all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(DEVICE)
        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.cpu().numpy())

# Metrics
accuracy = accuracy_score(all_labels, all_predictions)

report = classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

print("\n" + "=" * 50)
print("TEST RESULTS")
print("=" * 50)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Waste Classification - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()

# Save metrics
results = {
    "test_accuracy": float(accuracy),
    "total_test_images": len(test_dataset),
    "class_names": class_names,
    "classification_report": report,
    "confusion_matrix": cm.tolist()
}

with open(
    RESULT_DIR / "evaluation_results.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\nEvaluation completed!")
print("Confusion matrix:", RESULT_DIR / "confusion_matrix.png")
print("Evaluation results:", RESULT_DIR / "evaluation_results.json")
