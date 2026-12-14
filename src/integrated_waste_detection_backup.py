
from collections import defaultdict, deque

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO


# ==========================================
# 1. CONFIGURATION
# ==========================================

YOLO_PATH = (
    "runs/detect/waste_detection/"
    "yolo11n_combined_finetune/weights/best.pt"
)

MOBILENET_PATH = "models/real_world_finetuned.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

YOLO_IMAGE_SIZE = 320
YOLO_CONFIDENCE = 0.25
SMOOTHING_FRAMES = 7

CLASS_NAMES = ["DRY", "WET"]

# Detection zone for 640 x 480 camera.
# Adjust after checking the green rectangle.
ROI_X1 = 80
ROI_Y1 = 80
ROI_X2 = 560
ROI_Y2 = 460


# ==========================================
# 2. MOBILENET PREPROCESSING
# ==========================================

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# 3. LOAD YOLO
# ==========================================

print("Loading YOLO detector...")

detector = YOLO(YOLO_PATH)

print("YOLO loaded successfully!")


# ==========================================
# 4. LOAD MOBILENET
# ==========================================

print("Loading MobileNet classifier...")

checkpoint = torch.load(
    MOBILENET_PATH,
    map_location=DEVICE,
    weights_only=False
)

class_names = checkpoint["class_names"]

if class_names != ["dry", "wet"]:
    raise ValueError(f"Unexpected class order: {class_names}")

classifier = models.mobilenet_v3_small(weights=None)

input_features = classifier.classifier[3].in_features

classifier.classifier[3] = nn.Linear(
    input_features,
    len(class_names)
)

classifier.load_state_dict(checkpoint["model_state_dict"])
classifier = classifier.to(DEVICE)
classifier.eval()

print("MobileNet loaded successfully!")
print("Classes:", class_names)
print("Device:", DEVICE)


# ==========================================
# 5. PREDICTION HISTORY
# ==========================================

prediction_history = defaultdict(
    lambda: deque(maxlen=SMOOTHING_FRAMES)
)


# ==========================================
# 6. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

print(
    "Camera resolution:",
    cap.get(cv2.CAP_PROP_FRAME_WIDTH),
    "x",
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

print("\nIntegrated waste detection started.")
print("Place waste inside the green detection zone.")
print("Press Q to quit.")


# ==========================================
# 7. LIVE DETECTION
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame unavailable.")
            break

        h, w = frame.shape[:2]

        # Scale ROI from reference 640 x 480
        sx = w / 640.0
        sy = h / 480.0

        rx1 = max(0, min(int(ROI_X1 * sx), w - 1))
        ry1 = max(0, min(int(ROI_Y1 * sy), h - 1))
        rx2 = max(rx1 + 1, min(int(ROI_X2 * sx), w))
        ry2 = max(ry1 + 1, min(int(ROI_Y2 * sy), h))

        display_frame = frame.copy()

        # Draw fixed detection zone
        cv2.rectangle(
            display_frame,
            (rx1, ry1),
            (rx2, ry2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            display_frame,
            "DETECTION ZONE",
            (rx1 + 5, max(ry1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        # ======================================
        # YOLO FULL-FRAME DETECTION
        # ======================================

        results = detector.track(
            frame,
            imgsz=YOLO_IMAGE_SIZE,
            conf=YOLO_CONFIDENCE,
            device=0 if DEVICE.type == "cuda" else "cpu",
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        result = results[0]

        if result.boxes is not None and len(result.boxes) > 0:

            boxes = result.boxes

            coordinates = boxes.xyxy.cpu().numpy()
            confidences = boxes.conf.cpu().numpy()

            if boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
            else:
                track_ids = [None] * len(coordinates)

            for i, coords in enumerate(coordinates):

                # Original full-frame YOLO coordinates
                x1, y1, x2, y2 = coords

                x1 = max(0, min(int(round(x1)), w - 1))
                y1 = max(0, min(int(round(y1)), h - 1))
                x2 = max(0, min(int(round(x2)), w))
                y2 = max(0, min(int(round(y2)), h))

                if x2 <= x1 or y2 <= y1:
                    continue

                # Filter detections outside ROI
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                if not (
                    rx1 <= center_x <= rx2
                    and ry1 <= center_y <= ry2
                ):
                    continue

                yolo_conf = float(confidences[i])

                track_id = (
                    int(track_ids[i])
                    if track_ids[i] is not None
                    else f"untracked_{i}"
                )

                # ==================================
                # CROP WASTE OBJECT
                # ==================================

                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                rgb_crop = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGR2RGB
                )

                pil_image = Image.fromarray(rgb_crop)

                input_tensor = transform(
                    pil_image
                ).unsqueeze(0).to(DEVICE)

                # ==================================
                # MOBILENET CLASSIFICATION
                # ==================================

                with torch.inference_mode():

                    output = classifier(input_tensor)

                    probabilities = torch.softmax(
                        output,
                        dim=1
                    )[0]

                prediction_history[track_id].append(
                    probabilities.detach().cpu()
                )

                average_probabilities = torch.stack(
                    list(prediction_history[track_id])
                ).mean(dim=0)

                predicted_index = int(
                    average_probabilities.argmax().item()
                )

                label = CLASS_NAMES[predicted_index]

                class_conf = float(
                    average_probabilities[predicted_index].item()
                )

                # ==================================
                # DRAW BOUNDING BOX
                # ==================================

                color = (
                    (0, 255, 0)
                    if label == "DRY"
                    else (0, 165, 255)
                )

                cv2.rectangle(
                    display_frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Label above the box
                label_text = (
                    f"{label}: {class_conf * 100:.1f}%"
                )

                text_y = max(y1 - 10, 20)

                cv2.putText(
                    display_frame,
                    label_text,
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                # Tracking ID
                cv2.putText(
                    display_frame,
                    f"ID: {track_id}",
                    (x1, min(y2 + 20, h - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                # YOLO confidence
                cv2.putText(
                    display_frame,
                    f"YOLO: {yolo_conf * 100:.1f}%",
                    (x1, min(y2 + 40, h - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

        # ======================================
        # DISPLAY
        # ======================================

        cv2.imshow(
            "Waste Sorting - YOLO + MobileNet",
            display_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("\nWebcam released successfully.")
