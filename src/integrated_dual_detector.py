
from collections import deque
import os
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO


# ==========================================
# 1. CONFIGURATION
# ==========================================

WASTE_MODEL_PATH = (
    "runs/detect/waste_detection/"
    "yolo11n_combined_finetune/weights/best.pt"
)

PERSON_MODEL_PATH = "yolo11n.pt"
MOBILENET_PATH = "models/real_world_corrected.pth"
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

YOLO_DEVICE = 0 if DEVICE.type == "cuda" else "cpu"

IMAGE_SIZE = 640

WASTE_CONF = 0.15
PERSON_CONF = 0.60
YOLO_IOU = 0.50

PERSON_CONFIRM_FRAMES = 3

SMOOTHING_FRAMES = 5
DETECTION_CONFIRM_FRAMES = 3
MAX_MISSED_FRAMES = 5

# Classification stability
INITIAL_CLASS_CONFIDENCE = 0.70
INITIAL_CLASS_MARGIN = 0.20

CLASS_SWITCH_CONFIDENCE = 0.85
CLASS_SWITCH_MARGIN = 0.30
CLASS_SWITCH_FRAMES = 7

# Bounding-box smoothing
BOX_ALPHA = 0.65

# Crop configuration
CROP_PADDING = 0.05
MIN_CROP_WIDTH = 40
MIN_CROP_HEIGHT = 40

# Blur filtering
MIN_LAPLACIAN_VARIANCE = 30.0

CLASS_NAMES = ["DRY", "WET"]

ROI_X1, ROI_Y1 = 180, 100
ROI_X2, ROI_Y2 = 480, 400

DEBUG_DIR = "debug_crops"
os.makedirs(DEBUG_DIR, exist_ok=True)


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
# 3. LOAD YOLO MODELS
# ==========================================

print("Loading waste detector...")

waste_detector = YOLO(WASTE_MODEL_PATH)

print("Waste detector loaded!")

print("Loading person detector...")

person_detector = YOLO(PERSON_MODEL_PATH)

print("Person detector loaded!")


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
    raise ValueError(
        f"Unexpected class order: {class_names}. "
        "Expected ['dry', 'wet']."
    )

classifier = models.mobilenet_v3_small(weights=None)

input_features = classifier.classifier[3].in_features

classifier.classifier[3] = nn.Linear(
    input_features,
    2
)

classifier.load_state_dict(
    checkpoint["model_state_dict"]
)

classifier = classifier.to(DEVICE)
classifier.eval()

print("MobileNet loaded successfully!")
print("Classes:", class_names)
print("Device:", DEVICE)


# ==========================================
# 5. TRACK MEMORY
# ==========================================

tracks = {}


def create_track():

    return {
        "hits": 0,
        "missed": 0,
        "box": None,

        "probabilities": deque(
            maxlen=SMOOTHING_FRAMES
        ),

        "stable_label": None,

        "pending_label": None,
        "pending_count": 0,

        "confidence": 0.0
    }


# ==========================================
# 6. PERSON / WASTE FILTER
# ==========================================

def is_false_waste_detection(waste_box, person_boxes):

    wx1, wy1, wx2, wy2 = waste_box

    waste_area = max(
        1,
        (wx2 - wx1) * (wy2 - wy1)
    )

    waste_cx = (wx1 + wx2) / 2
    waste_cy = (wy1 + wy2) / 2

    for px1, py1, px2, py2, person_conf in person_boxes:

        ix1 = max(wx1, px1)
        iy1 = max(wy1, py1)

        ix2 = min(wx2, px2)
        iy2 = min(wy2, py2)

        if ix2 <= ix1 or iy2 <= iy1:
            continue

        intersection = (
            (ix2 - ix1) * (iy2 - iy1)
        )

        overlap_ratio = intersection / waste_area

        core_x1 = px1 + 0.15 * (px2 - px1)
        core_x2 = px2 - 0.15 * (px2 - px1)

        core_y1 = py1 + 0.05 * (py2 - py1)
        core_y2 = py1 + 0.85 * (py2 - py1)

        center_inside_core = (
            core_x1 <= waste_cx <= core_x2
            and core_y1 <= waste_cy <= core_y2
        )

        if (
            overlap_ratio >= 0.80
            and center_inside_core
        ):
            return True

    return False


# ==========================================
# 7. BOUNDING BOX SMOOTHING
# ==========================================

def smooth_box(old_box, new_box):

    if old_box is None:
        return new_box

    return (
        BOX_ALPHA * new_box
        + (1.0 - BOX_ALPHA) * old_box
    )


# ==========================================
# 8. CREATE PADDED CLASSIFICATION CROP
# ==========================================

def create_classification_crop(frame, box):

    h, w = frame.shape[:2]

    x1, y1, x2, y2 = box

    box_w = x2 - x1
    box_h = y2 - y1

    if (
        box_w < MIN_CROP_WIDTH
        or box_h < MIN_CROP_HEIGHT
    ):
        return None

    pad_x = int(box_w * CROP_PADDING)
    pad_y = int(box_h * CROP_PADDING)

    sx1 = max(0, x1 - pad_x)
    sy1 = max(0, y1 - pad_y)

    sx2 = min(w, x2 + pad_x)
    sy2 = min(h, y2 + pad_y)

    crop = frame[sy1:sy2, sx1:sx2]

    if crop.size == 0:
        return None

    return crop


# ==========================================
# 9. IMAGE QUALITY CHECK
# ==========================================

def is_crop_blurry(crop):

    gray = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2GRAY
    )

    variance = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    return variance < MIN_LAPLACIAN_VARIANCE, variance


# ==========================================
# 10. MOBILENET CLASSIFICATION
# ==========================================

def classify_waste(crop):

    rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(rgb)

    input_tensor = transform(
        pil_image
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        output = classifier(input_tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]

    return probabilities.detach().cpu()


# ==========================================
# 11. STABLE CLASSIFICATION
# ==========================================

def update_stable_class(track, average):

    prob_dry = float(average[0])
    prob_wet = float(average[1])

    predicted_index = (
        0 if prob_dry >= prob_wet else 1
    )

    candidate_label = CLASS_NAMES[predicted_index]

    candidate_conf = max(
        prob_dry,
        prob_wet
    )

    confidence_margin = abs(
        prob_dry - prob_wet
    )

    # Initial classification
    if track["stable_label"] is None:

        if (
            len(track["probabilities"]) >= 5
            and candidate_conf >= INITIAL_CLASS_CONFIDENCE
            and confidence_margin >= INITIAL_CLASS_MARGIN
        ):

            track["stable_label"] = candidate_label

            track["pending_label"] = None
            track["pending_count"] = 0

    # Prediction agrees with existing label
    elif candidate_label == track["stable_label"]:

        track["pending_label"] = None
        track["pending_count"] = 0

    # Prediction disagrees with existing label
    else:

        if (
            candidate_conf >= CLASS_SWITCH_CONFIDENCE
            and confidence_margin >= CLASS_SWITCH_MARGIN
        ):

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

        track["confidence"] = float(
            average[stable_index]
        )


# ==========================================
# 12. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

print("\nDUAL DETECTOR SYSTEM STARTED")
print("Press Q to quit.")


# ==========================================
# 13. MAIN LOOP
# ==========================================

person_streak = 0

try:

    while True:

        ret, frame = cap.read()

        if not ret:

            print("Camera frame unavailable.")
            break

        h, w = frame.shape[:2]

        display = frame.copy()

        sx = w / 640.0
        sy = h / 480.0

        rx1 = int(ROI_X1 * sx)
        ry1 = int(ROI_Y1 * sy)

        rx2 = int(ROI_X2 * sx)
        ry2 = int(ROI_Y2 * sy)

        # ==================================
        # AGE EXISTING TRACKS
        # ==================================

        for track in tracks.values():

            track["missed"] += 1

        # ==================================
        # PERSON DETECTION
        # ==================================

        person_results = person_detector.predict(
            source=frame,
            classes=[0],
            conf=PERSON_CONF,
            iou=YOLO_IOU,
            imgsz=IMAGE_SIZE,
            device=YOLO_DEVICE,
            verbose=False
        )

        person_boxes = []

        for result in person_results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                coords = box.xyxy[0].cpu().numpy()

                px1, py1, px2, py2 = map(
                    int,
                    coords
                )

                confidence = float(box.conf[0])

                person_boxes.append(
                    (px1, py1, px2, py2, confidence)
                )

        if person_boxes:
            person_streak += 1
        else:
            person_streak = 0

        person_confirmed = (
            person_streak >= PERSON_CONFIRM_FRAMES
        )

        if person_confirmed:

            for px1, py1, px2, py2, confidence in person_boxes:

                cv2.rectangle(
                    display,
                    (px1, py1),
                    (px2, py2),
                    (255, 0, 255),
                    2
                )

                cv2.putText(
                    display,
                    f"PERSON {confidence:.2f}",
                    (px1, max(py1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 0, 255),
                    2
                )

        # ==================================
        # WASTE DETECTION + BYTETRACK
        # ==================================

        waste_results = waste_detector.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=IMAGE_SIZE,
            conf=WASTE_CONF,
            iou=YOLO_IOU,
            device=YOLO_DEVICE,
            verbose=False
        )

        result = waste_results[0]

        if (
            result.boxes is not None
            and result.boxes.id is not None
        ):

            boxes = result.boxes.xyxy.cpu().numpy()

            track_ids = (
                result.boxes.id.int().cpu().tolist()
            )

            confidences = (
                result.boxes.conf.cpu().tolist()
            )

            for coords, track_id, yolo_conf in zip(
                boxes,
                track_ids,
                confidences
            ):

                x1, y1, x2, y2 = map(
                    int,
                    map(round, coords)
                )

                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))

                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))

                if x2 <= x1 or y2 <= y1:
                    continue

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # ROI filtering
                if not (
                    rx1 <= cx <= rx2
                    and ry1 <= cy <= ry2
                ):
                    continue

                # Person filtering
                if person_confirmed:

                    if is_false_waste_detection(
                        (x1, y1, x2, y2),
                        person_boxes
                    ):
                        continue

                if track_id not in tracks:

                    tracks[track_id] = create_track()

                track = tracks[track_id]

                track["hits"] += 1
                track["missed"] = 0

                new_box = torch.tensor(
                    [x1, y1, x2, y2],
                    dtype=torch.float32
                )

                track["box"] = smooth_box(
                    track["box"],
                    new_box
                )

                if track["hits"] < DETECTION_CONFIRM_FRAMES:
                    continue

                # ==================================
                # CREATE PADDED CLASSIFICATION CROP
                # ==================================

                crop = create_classification_crop(
                    frame,
                    (x1, y1, x2, y2)
                )

                if crop is None:
                    continue

                crop_h, crop_w = crop.shape[:2]

                print(
                    f"ID {track_id} | "
                    f"Crop size: {crop_w}x{crop_h}"
                )

                # Save exact classifier crop
                crop_path = os.path.join(
                    DEBUG_DIR,
                    f"crop_{track_id}.jpg"
                )

                cv2.imwrite(
                    crop_path,
                    crop
                )

                # ==================================
                # CHECK IMAGE BLUR
                # ==================================

                blurry, blur_score = is_crop_blurry(crop)

                if blurry:

                    print(
                        f"ID {track_id} | "
                        f"Skipped blurry crop | "
                        f"Score: {blur_score:.2f}"
                    )

                    continue

                # ==================================
                # MOBILENET CLASSIFICATION
                # ==================================

                probabilities = classify_waste(crop)

                track["probabilities"].append(
                    probabilities
                )

                average = torch.stack(
                    list(track["probabilities"])
                ).mean(dim=0)

                prob_dry = float(average[0])
                prob_wet = float(average[1])

                print(
                    f"ID {track_id} | "
                    f"DRY: {prob_dry * 100:.1f}% | "
                    f"WET: {prob_wet * 100:.1f}%"
                )

                # ==================================
                # UPDATE STABLE CLASS
                # ==================================

                update_stable_class(
                    track,
                    average
                )

        # ==================================
        # DRAW WASTE TRACKS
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
                int,
                track["box"].tolist()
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
                label += " TRACKING"

            cv2.rectangle(
                display,
                (bx1, by1),
                (bx2, by2),
                color,
                2
            )

            cv2.putText(
                display,
                f"WASTE ID {track_id} | {label}",
                (bx1, max(by1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2
            )

            if track["stable_label"] is not None:

                cv2.putText(
                    display,
                    f"{track['confidence'] * 100:.1f}%",
                    (bx1, min(by2 + 20, h - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1
                )

        for track_id in expired:

            del tracks[track_id]

        # ==================================
        # DRAW ROI AND STATUS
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

        person_status = (
            "PERSON CONFIRMED"
            if person_confirmed
            else "NO CONFIRMED PERSON"
        )

        cv2.putText(
            display,
            person_status,
            (15, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 255),
            2
        )

        cv2.imshow(
            "Dual Detector - Waste Sorting",
            display
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()

    cv2.destroyAllWindows()

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    print("Webcam released successfully.")
