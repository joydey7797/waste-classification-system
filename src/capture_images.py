
import cv2
from pathlib import Path
from datetime import datetime

# Dataset directories
BASE_DIR = Path("dataset/real_world_corrections")

DRY_DIR = BASE_DIR / "dry"
WET_DIR = BASE_DIR / "wet"

# Create folders automatically
DRY_DIR.mkdir(parents=True, exist_ok=True)
WET_DIR.mkdir(parents=True, exist_ok=True)


def count_images(folder):
    extensions = {".jpg", ".jpeg", ".png"}
    return sum(
        1 for file in folder.iterdir()
        if file.suffix.lower() in extensions
    )


def main():

    # Open laptop webcam
    camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("ERROR: Cannot access webcam!")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=" * 45)
    print("REAL-WORLD WASTE DATASET COLLECTOR")
    print("=" * 45)
    print("D = Capture DRY waste")
    print("W = Capture WET waste")
    print("Q = Exit")
    print("=" * 45)

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Unable to read camera frame.")
            break

        # Current image counts
        dry_count = count_images(DRY_DIR)
        wet_count = count_images(WET_DIR)

        # Display instructions
        cv2.rectangle(
            frame, (0, 0), (640, 115), (0, 0, 0), -1
        )

        cv2.putText(
            frame,
            "REAL-WORLD WASTE COLLECTOR",
            (15, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"D: Capture DRY ({dry_count})",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"W: Capture WET ({wet_count})",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255),
            2
        )

        cv2.putText(
            frame,
            "Press Q to exit",
            (15, 455),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Waste Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        # Capture dry waste
        if key == ord("d"):

            filename = (
                "dry_" +
                datetime.now().strftime("%Y%m%d_%H%M%S_%f") +
                ".jpg"
            )

            image_path = DRY_DIR / filename

            cv2.imwrite(str(image_path), frame)

            print("DRY image saved:", filename)

        # Capture wet waste
        elif key == ord("w"):

            filename = (
                "wet_" +
                datetime.now().strftime("%Y%m%d_%H%M%S_%f") +
                ".jpg"
            )

            image_path = WET_DIR / filename

            cv2.imwrite(str(image_path), frame)

            print("WET image saved:", filename)

        # Exit
        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

    print("\nDataset collection stopped.")
    print("Dry images:", count_images(DRY_DIR))
    print("Wet images:", count_images(WET_DIR))


if __name__ == "__main__":
    main()
