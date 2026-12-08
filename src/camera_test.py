
import cv2
import torch
import torch.nn as nn
import numpy as np

from pathlib import Path
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
from PIL import Image


# ---------------- CONFIGURATION ----------------

MODEL_PATH = Path("models/best_model.pth")
IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Prediction every few frames
PREDICTION_INTERVAL = 5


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


# ---------------- LOAD MODEL ----------------

def load_model():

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


# ---------------- PREDICTION ----------------

def predict_frame(frame, model, class_names):

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb_frame)

    input_tensor = transform(image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )[0]

        confidence, predicted_index = torch.max(
            probabilities, dim=0
        )

    predicted_class = class_names[
        predicted_index.item()
    ]

    confidence = confidence.item() * 100

    return predicted_class, confidence


# ---------------- MAIN WEBCAM ----------------

def main():

    model, class_names = load_model()

    camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("Error: Cannot access webcam!")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nWebcam started!")
    print("Press Q to exit.")

    frame_count = 0

    predicted_class = "Detecting..."
    confidence = 0.0

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Error reading webcam frame.")
            break

        frame_count += 1

        # Predict every 5 frames
        if frame_count % PREDICTION_INTERVAL == 0:

            predicted_class, confidence = predict_frame(
                frame,
                model,
                class_names
            )

        # Display prediction
        label = (
            f"{predicted_class.upper()} "
            f"({confidence:.2f}%)"
        )

        cv2.rectangle(
            frame,
            (10, 10),
            (380, 65),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            label,
            (20, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Press Q to quit",
            (20, 460),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Dry and Wet Waste Classification",
            frame
        )

        # Exit using Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

    print("Webcam closed.")


if __name__ == "__main__":
    main()
