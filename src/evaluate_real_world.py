
import json
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from torch import nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

DATA_DIR = Path("dataset/real_world/split/test")
MODEL_PATH = Path("models/real_world_finetuned.pth")
RESULT_DIR = Path("results")

IMAGE_SIZE = 224
BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=test_transform
)

class_names = test_dataset.classes

if class_names != ["dry", "wet"]:
    raise ValueError(f"Unexpected classes: {class_names}")

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model = models.mobilenet_v3_small(weights=None)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    len(class_names)
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(predictions.cpu().numpy())

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\n" + "=" * 50)
print("REAL-WORLD TEST RESULTS")
print("=" * 50)

print(f"Test images: {len(test_dataset)}")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

report_text = classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    zero_division=0
)

print(report_text)

cm = confusion_matrix(
    all_labels,
    all_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(cmap="Blues", values_format="d")
plt.title("Real-World Waste Classification")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "real_world_confusion_matrix.png",
    dpi=300
)

plt.show()

results = {
    "accuracy": float(accuracy),
    "test_images": len(test_dataset),
    "class_names": class_names,
    "classification_report": classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    ),
    "confusion_matrix": cm.tolist()
}

with open(
    RESULT_DIR / "real_world_evaluation.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\nEvaluation completed!")
print("Confusion matrix saved.")
print("Results saved.")
