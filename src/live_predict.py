
import cv2
import torch
import torch.nn as nn

from pathlib import Path
from collections import deque
from torchvision import transforms
from torchvision.models import mobilenet_v3_small


# ---------------- CONFIGURATION ----------------

MODEL_PATH = Path("models/real_world_finetuned.pth")

IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 70
SMOOTHING_FRAMES = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------- TRANSFORMATION ----------------

transform = transforms.Compose([
    transforms.ToPILImage(),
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

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!")
    print("Device:", DEVICE)
    print("Classes:", class_names)

    return model, class_names


# ---------------- LIVE PREDICTION ----------------

def live_prediction(model, class_names):

    camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    prediction_history = deque(
        maxlen=SMOOTHING_FRAMES
    )

    print("\nLive waste classification started.")
    print("Press Q to quit.")

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Failed to capture frame.")
                break

            # Mirror only the display
            display_frame = cv2.flip(frame, 1)

            # Convert original frame BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            input_tensor = transform(
                rgb_frame
            ).unsqueeze(0).to(DEVICE)

            with torch.inference_mode():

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

            confidence_percent = (
                confidence.item() * 100
            )

            prediction_history.append(
                (predicted_class, confidence_percent)
            )

            # Majority vote over recent frames
            class_votes = {}

            for label, score in prediction_history:
                class_votes[label] = (
                    class_votes.get(label, 0) + 1
                )

            stable_class = max(
                class_votes,
                key=class_votes.get
            )

            stable_scores = [
                score for label, score in prediction_history
                if label == stable_class
            ]

            stable_confidence = sum(
                stable_scores
            ) / len(stable_scores)

            if stable_confidence < CONFIDENCE_THRESHOLD:
                display_label = "UNCERTAIN"
                color = (0, 165, 255)

            else:
                display_label = stable_class.upper()

                color = (
                    (0, 255, 0)
                    if stable_class == "dry"
                    else (255, 200, 0)
                )

            # Display prediction
            cv2.putText(
                display_frame,
                f"Prediction: {display_label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2
            )

            cv2.putText(
                display_frame,
                f"Confidence: {stable_confidence:.2f}%",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display_frame,
                "Q: Quit",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Real-Time Waste Classification",
                display_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()


# ---------------- MAIN ----------------

if __name__ == "__main__":

    model, class_names = load_model()

    live_prediction(
        model,
        class_names
    )
