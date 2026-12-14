
import cv2
import torch
from ultralytics import YOLO

MODEL_PATH = (
    "runs/detect/waste_detection/"
    "yolo11n_combined_finetune/weights/best.pt"
)

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

DEVICE = 0 if torch.cuda.is_available() else "cpu"

CONF = 0.25
IMG_SIZE = 320
CONFIRM_FRAMES = 3

# ByteTrack maintains object identities between frames.
track_history = {}

print("Stable YOLO camera detection started.")
print("Press Q to quit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            source=frame,
            imgsz=IMG_SIZE,
            conf=CONF,
            iou=0.45,
            device=DEVICE,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        result = results[0]
        output = frame.copy()

        current_ids = set()

        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()

            for box, track_id, score in zip(boxes, ids, scores):
                current_ids.add(track_id)

                track_history[track_id] = (
                    track_history.get(track_id, 0) + 1
                )

                # Display only after 3 consecutive tracked frames.
                if track_history[track_id] < CONFIRM_FRAMES:
                    continue

                x1, y1, x2, y2 = map(int, box)

                cv2.rectangle(
                    output,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = f"WASTE {score:.2f}"

                cv2.putText(
                    output,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # Remove IDs that are no longer present.
        for track_id in list(track_history):
            if track_id not in current_ids:
                del track_history[track_id]

        cv2.imshow("Stable YOLO Detection", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Camera released.")
