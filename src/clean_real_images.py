
import cv2
from pathlib import Path

RAW_DIR = Path("dataset/real_world/raw")
CLEAN_DIR = Path("dataset/real_world/cleaned")

CLASSES = ["dry", "wet"]

for category in CLASSES:
    input_dir = RAW_DIR / category
    output_dir = CLEAN_DIR / category

    output_dir.mkdir(parents=True, exist_ok=True)

    for image_path in input_dir.iterdir():

        if image_path.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print("Unreadable:", image_path.name)
            continue

        height, width = image.shape[:2]

        # Remove top instruction bar and bottom text
        top = round(height * 115 / 480)
        bottom = round(height * 440 / 480)

        cleaned = image[top:bottom, :]

        # Save without stretching
        output_path = output_dir / (
            image_path.stem + ".jpg"
        )

        cv2.imwrite(
            str(output_path),
            cleaned,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        print("Cleaned:", image_path.name)

print("\nCleaning completed!")
