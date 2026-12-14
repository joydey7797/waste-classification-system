
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

CONFIDENCE = 0.60
REQUIRED_FRAMES = 3
person_streak = 0

print("Stable person detection started. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        source=frame,
        classes=[0],
        conf=CONFIDENCE,
        imgsz=640,
        verbose=False
    )

    detections = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )
            confidence = float(box.conf[0])
            detections.append((x1, y1, x2, y2, confidence))

    if detections:
        person_streak += 1
    else:
        person_streak = 0

    stable_person = person_streak >= REQUIRED_FRAMES

    if stable_person:
        for x1, y1, x2, y2, confidence in detections:
            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"PERSON {confidence:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    status = "PERSON CONFIRMED" if stable_person else "VERIFYING..."

    cv2.putText(
        frame,
        status,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("Stable Person Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("Webcam released.")
