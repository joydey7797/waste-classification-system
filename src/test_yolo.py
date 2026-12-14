
import cv2
import torch
from ultralytics import YOLO


# ---------------- CONFIGURATION ----------------

MODEL_PATH = "yolo11n.pt"
CAMERA_INDEX = 1
IMAGE_SIZE = 640

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ---------------- LOAD MODEL ----------------

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("YOLO loaded successfully!")
print("CUDA available:", torch.cuda.is_available())
print("Inference device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ---------------- OPEN CAMERA ----------------

camera = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\nYOLO webcam detection started.")
print("Press Q to quit.")


# ---------------- DETECTION LOOP ----------------

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        with torch.inference_mode():
            results = model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=0.35,
                device=DEVICE,
                verbose=False
            )

        annotated_frame = results[0].plot()

        cv2.imshow(
            "YOLO Object Detection Test",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Webcam released successfully.")
