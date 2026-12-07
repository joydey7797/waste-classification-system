
import cv2
from pathlib import Path

# Dataset folders
DRY_FOLDER = Path("dataset/raw/dry")
WET_FOLDER = Path("dataset/raw/wet")

DRY_FOLDER.mkdir(parents=True, exist_ok=True)
WET_FOLDER.mkdir(parents=True, exist_ok=True)

# Count existing images to avoid overwriting them
dry_count = len(list(DRY_FOLDER.glob("*.jpg")))
wet_count = len(list(WET_FOLDER.glob("*.jpg")))

# Start laptop camera
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Error: Camera not detected!")
    raise SystemExit

print("Waste image collection started!")
print("D = Capture dry waste")
print("W = Capture wet waste")
print("Q = Quit")

while True:
    ret, frame = camera.read()

    if not ret:
        print("Unable to capture frame.")
        break

    display = frame.copy()

    cv2.putText(
        display,
        "D: Dry | W: Wet | Q: Quit",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        f"Dry: {dry_count} | Wet: {wet_count}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow("Waste Dataset Collection", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('d'):
        dry_count += 1
        filename = DRY_FOLDER / f"dry_{dry_count:04d}.jpg"
        cv2.imwrite(str(filename), frame)
        print("Saved:", filename)

    elif key == ord('w'):
        wet_count += 1
        filename = WET_FOLDER / f"wet_{wet_count:04d}.jpg"
        cv2.imwrite(str(filename), frame)
        print("Saved:", filename)

    elif key == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print("\nDataset collection finished!")
print("Dry images:", dry_count)
print("Wet images:", wet_count)
