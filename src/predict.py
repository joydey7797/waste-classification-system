
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small


# ---------------- CONFIGURATION ----------------

MODEL_PATH = Path("models/real_world_finetuned.pth")
IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- IMAGE TRANSFORMATION ----------------

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------- LOAD TRAINED MODEL ----------------

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = mobilenet_v3_small(weights=None)

    input_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(
        input_features,
        len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!")
    print("Device:", DEVICE)
    print("Classes:", class_names)

    return model, class_names


# ---------------- PREDICT IMAGE ----------------


def predict_image(image_path, model, class_names):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as error:
        raise ValueError(
            f"Could not read image: {image_path}"
        ) from error

    input_tensor = transform(image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    with torch.inference_mode():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

        confidence, predicted_index = torch.max(
            probabilities, dim=0
        )

    predicted_class = class_names[predicted_index.item()]
    confidence_percent = confidence.item() * 100

    print("\n" + "=" * 40)
    print("WASTE CLASSIFICATION RESULT")
    print("=" * 40)

    print("Image:", image_path.name)
    print("Prediction:", predicted_class.upper())
    print(f"Confidence: {confidence_percent:.2f}%")

    if confidence_percent < 70:
        print("WARNING: Low confidence. Please inspect manually.")

    print("\nClass probabilities:")

    for index, class_name in enumerate(class_names):
        probability = probabilities[index].item() * 100
        print(f"{class_name.upper():10s}: {probability:.2f}%")

    plt.figure(figsize=(7, 6))
    plt.imshow(image)
    plt.title(
        f"Prediction: {predicted_class.upper()}\n"
        f"Confidence: {confidence_percent:.2f}%"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# ---------------- MAIN ----------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Dry and Wet Waste Image Prediction"
    )

    parser.add_argument(
        "image",
        help="Path to the input image"
    )

    args = parser.parse_args()

    model, class_names = load_model()

    predict_image(
        args.image,
        model,
        class_names
    )
