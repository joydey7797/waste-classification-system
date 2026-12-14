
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

print("YOLO-only camera test started.")
print("Press Q to quit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        results = model.predict(
            source=frame,
            imgsz=320,
            conf=0.25,
            iou=0.45,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False
        )

        result = results[0]

        # Draw YOLO's original predictions
        output = result.plot()

        cv2.imshow("YOLO Only - Detection Test", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Camera released.")

