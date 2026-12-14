
import cv2
from pathlib import Path

SAVE_DIR = Path("dataset/background_capture/images")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

count = len(list(SAVE_DIR.glob("*.jpg")))

print("BACKGROUND IMAGE COLLECTION")
print("S = Save image")
print("Q = Quit")
print("Capture images WITHOUT any waste.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        display = frame.copy()

        cv2.putText(
            display,
            "BACKGROUND DATA COLLECTION",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "S = SAVE | Q = QUIT",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Saved: {count}",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.imshow("Background Capture", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            filename = SAVE_DIR / f"background_{count + 1:03d}.jpg"

            if cv2.imwrite(str(filename), frame):
                count += 1
                print("Saved:", filename)

        elif key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

print(f"Collection finished. Total images: {count}")
