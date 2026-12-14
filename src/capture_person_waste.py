
import cv2
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path("dataset/person_waste_capture")

CATEGORIES = {
    "1": "person_only",
    "2": "person_holding_waste",
    "3": "waste_only"
}

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720

# ==========================================
# CREATE DIRECTORIES
# ==========================================

for folder in CATEGORIES.values():
    (BASE_DIR / folder).mkdir(parents=True, exist_ok=True)


def get_next_number(folder):
    existing = list(folder.glob("*.jpg"))
    return len(existing) + 1


# ==========================================
# START CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, IMAGE_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMAGE_HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam.")

print("Camera opened successfully.")
print("Actual camera resolution:", 
      int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
      "x",
      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

print("\nCONTROLS:")
print("1 = Person only")
print("2 = Person holding waste")
print("3 = Waste only")
print("SPACE = Capture image")
print("Q = Quit")

current_category = "person_only"
last_capture_time = 0

import time

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame unavailable.")
            break

        display = frame.copy()

        folder = BASE_DIR / current_category

        cv2.putText(
            display,
            f"MODE: {current_category.upper()}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "1: Person | 2: Person + Waste | 3: Waste",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            "SPACE: Capture | Q: Quit",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        count = len(list(folder.glob("*.jpg")))

        cv2.putText(
            display,
            f"Captured in this category: {count}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )

        cv2.imshow("Person and Waste Dataset Capture", display)

        key = cv2.waitKey(1) & 0xFF

        # Switch category
        if key in [ord("1"), ord("2"), ord("3")]:
            current_category = CATEGORIES[chr(key)]
            print("Selected:", current_category)

        # Capture image
        elif key == 32:

            current_time = time.monotonic()

            if current_time - last_capture_time >= 0.6:

                folder = BASE_DIR / current_category

                number = get_next_number(folder)

                filename = f"{current_category}_{number:04d}.jpg"

                image_path = folder / filename

                success = cv2.imwrite(
                    str(image_path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95]
                )

                if success:
                    print("Saved:", image_path)
                    last_capture_time = current_time

        elif key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("\nCamera released.")
