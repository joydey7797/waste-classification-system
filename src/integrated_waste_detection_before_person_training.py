
from collections import deque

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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
YOLO_DEVICE = 0 if DEVICE.type == "cuda" else "cpu"

YOLO_IMAGE_SIZE = 640
YOLO_CONFIDENCE = 0.15
YOLO_IOU = 0.50

SMOOTHING_FRAMES = 7
CLASS_SWITCH_FRAMES = 5
CLASS_SWITCH_CONFIDENCE = 0.85

DETECTION_CONFIRM_FRAMES = 3
MAX_MISSED_FRAMES = 5

# Bounding box smoothing:
# Higher alpha = faster response, lower alpha = smoother box.
BOX_ALPHA = 0.65

CLASS_NAMES = ["DRY", "WET"]

ROI_X1, ROI_Y1 = 180, 100
ROI_X2, ROI_Y2 = 480, 400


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
classifier.classifier[3] = nn.Linear(input_features, 2)

classifier.load_state_dict(checkpoint["model_state_dict"])
classifier = classifier.to(DEVICE)
classifier.eval()

print("MobileNet loaded successfully!")
print("Classes:", class_names)
print("Device:", DEVICE)


# ==========================================
# 5. TRACK MEMORY
# ==========================================

# Each object has its own persistent track ID.
tracks = {}


def create_track():
    return {
        "hits": 0,
        "missed": 0,
        "box": None,
        "probabilities": deque(maxlen=SMOOTHING_FRAMES),
        "stable_label": None,
        "pending_label": None,
        "pending_count": 0,
        "confidence": 0.0,
        "last_yolo_conf": 0.0
    }


def smooth_box(old_box, new_box):
    if old_box is None:
        return new_box

    return (
        BOX_ALPHA * new_box
        + (1.0 - BOX_ALPHA) * old_box
    )


# ==========================================
# 6. START CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

print("\nIntegrated waste detection started.")
print("Place one waste object inside the green zone.")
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

        sx = w / 640.0
        sy = h / 480.0

        rx1 = int(ROI_X1 * sx)
        ry1 = int(ROI_Y1 * sy)
        rx2 = int(ROI_X2 * sx)
        ry2 = int(ROI_Y2 * sy)

        display = frame.copy()

        # Age all existing tracks.
        for track in tracks.values():
            track["missed"] += 1

        # ==================================
        # DRAW ROI
        # ==================================

        cv2.rectangle(
            display,
            (rx1, ry1),
            (rx2, ry2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "DETECTION ZONE",
            (rx1 + 5, max(ry1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        # ==================================
        # YOLO + BYTETRACK
        # ==================================

        results = detector.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=YOLO_IMAGE_SIZE,
            conf=YOLO_CONFIDENCE,
            iou=YOLO_IOU,
            device=YOLO_DEVICE,
            verbose=False
        )

        result = results[0]

        if (
            result.boxes is not None
            and result.boxes.id is not None
        ):

            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.int().cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()

            for coords, track_id, yolo_conf in zip(
                boxes, track_ids, confidences
            ):

                x1, y1, x2, y2 = map(
                    int, map(round, coords)
                )

                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))

                if x2 <= x1 or y2 <= y1:
                    continue

                # Only process objects whose centers
                # are inside the detection zone.
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                    continue

                # ==================================
                # GET PERSISTENT TRACK
                # ==================================

                if track_id not in tracks:
                    tracks[track_id] = create_track()

                track = tracks[track_id]

                track["hits"] += 1
                track["missed"] = 0
                track["last_yolo_conf"] = float(yolo_conf)

                new_box = torch.tensor(
                    [x1, y1, x2, y2],
                    dtype=torch.float32
                )

                old_box = track["box"]

                smoothed = smooth_box(old_box, new_box)
                track["box"] = smoothed

                # Wait for repeated detections.
                if track["hits"] < DETECTION_CONFIRM_FRAMES:
                    continue

                # ==================================
                # MOBILENET CLASSIFICATION
                # ==================================

                sx1, sy1, sx2, sy2 = map(
                    int, smoothed.tolist()
                )

                sx1 = max(0, min(sx1, w - 1))
                sy1 = max(0, min(sy1, h - 1))
                sx2 = max(0, min(sx2, w))
                sy2 = max(0, min(sy2, h))

                crop = frame[sy1:sy2, sx1:sx2]

                if crop.size == 0:
                    continue

                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb)

                input_tensor = transform(
                    pil_image
                ).unsqueeze(0).to(DEVICE)

                with torch.inference_mode():
                    output = classifier(input_tensor)
                    probabilities = torch.softmax(output, dim=1)[0]

                track["probabilities"].append(
                    probabilities.detach().cpu()
                )

                average = torch.stack(
                    list(track["probabilities"])
                ).mean(dim=0)

                predicted_index = int(average.argmax().item())
                candidate_label = CLASS_NAMES[predicted_index]
                candidate_conf = float(average[predicted_index])

                # ==================================
                # STABLE CLASSIFICATION
                # ==================================

                if track["stable_label"] is None:

                    # Wait for a few consistent observations
                    # before assigning the initial class.
                    if len(track["probabilities"]) >= 3:
                        track["stable_label"] = candidate_label

                elif candidate_label == track["stable_label"]:

                    track["pending_label"] = None
                    track["pending_count"] = 0

                elif candidate_conf >= CLASS_SWITCH_CONFIDENCE:

                    if track["pending_label"] == candidate_label:
                        track["pending_count"] += 1
                    else:
                        track["pending_label"] = candidate_label
                        track["pending_count"] = 1

                    if track["pending_count"] >= CLASS_SWITCH_FRAMES:
                        track["stable_label"] = candidate_label
                        track["pending_label"] = None
                        track["pending_count"] = 0

                else:
                    track["pending_label"] = None
                    track["pending_count"] = 0

                if track["stable_label"] is not None:
                    stable_index = CLASS_NAMES.index(
                        track["stable_label"]
                    )
                    track["confidence"] = float(average[stable_index])

        # ==================================
        # DRAW CURRENT AND TEMPORARILY LOST
        # TRACKS
        # ==================================

        expired = []

        for track_id, track in tracks.items():

            if track["missed"] > MAX_MISSED_FRAMES:
                expired.append(track_id)
                continue

            if track["hits"] < DETECTION_CONFIRM_FRAMES:
                continue

            if track["box"] is None:
                continue

            bx1, by1, bx2, by2 = map(
                int, track["box"].tolist()
            )

            bx1 = max(0, min(bx1, w - 1))
            by1 = max(0, min(by1, h - 1))
            bx2 = max(0, min(bx2, w))
            by2 = max(0, min(by2, h))

            if track["stable_label"] == "DRY":
                color = (0, 255, 0)
                label = "DRY"
            elif track["stable_label"] == "WET":
                color = (0, 165, 255)
                label = "WET"
            else:
                color = (255, 255, 0)
                label = "CLASSIFYING"

            if track["missed"] > 0:
                label += " (tracking)"

            cv2.rectangle(
                display,
                (bx1, by1),
                (bx2, by2),
                color,
                2
            )

            cv2.putText(
                display,
                f"ID {track_id} | {label}",
                (bx1, max(by1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

            if track["stable_label"] is not None:
                cv2.putText(
                    display,
                    f"MobileNet: {track['confidence'] * 100:.1f}%",
                    (bx1, min(by2 + 20, h - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1
                )

        for track_id in expired:
            del tracks[track_id]

        # ==================================
        # DISPLAY
        # ==================================

        cv2.imshow(
            "Waste Sorting - Stable Tracking",
            display
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()
    print("\nWebcam released successfully.")
