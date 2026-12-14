
import os
from pathlib import Path
from collections import Counter

from datasets import load_dataset, DownloadConfig, config
from PIL import Image
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================

OUTPUT_DIR = Path("dataset/person_detection")
IMAGE_DIR = OUTPUT_DIR / "images"
LABEL_DIR = OUTPUT_DIR / "labels"

MAX_IMAGES = 1000
MIN_PEOPLE = 1
MAX_PEOPLE = 5

# Retry settings for Hugging Face streaming
config.STREAMING_READ_MAX_RETRIES = 30
config.STREAMING_READ_RETRY_INTERVAL = 5

for folder in [IMAGE_DIR, LABEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD COCO DATASET
# ==========================================

print("Loading COCO 2017 training stream...")

dataset = load_dataset(
    "finedet/coco2017",
    split="train",
    streaming=True,
    download_config=DownloadConfig(
        max_retries=10,
        resume_download=True
    )
)

# ==========================================
# PROCESS IMAGES
# ==========================================

stats = Counter()
saved = 0
scanned = 0

print("\nPreparing person detection dataset...")

for index, row in enumerate(tqdm(dataset), start=1):

    scanned += 1

    categories = row["objects"]["category"]
    boxes = row["objects"]["bbox"]

    person_indices = [
        i for i, category in enumerate(categories)
        if category == 0
    ]

    people_count = len(person_indices)

    if not MIN_PEOPLE <= people_count <= MAX_PEOPLE:
        stats["Skipped: person count"] += 1
        continue

    image = row["image"]

    if image is None:
        stats["Skipped: missing image"] += 1
        continue

    try:
        image = image.convert("RGB")
        width, height = image.size

        if width <= 0 or height <= 0:
            stats["Skipped: invalid dimensions"] += 1
            continue

        # Convert person boxes to YOLO format
        label_lines = []

        for i in person_indices:

            x, y, w, h = boxes[i]

            if w <= 0 or h <= 0:
                continue

            # Clip coordinates to image boundaries
            x1 = max(0, min(x, width))
            y1 = max(0, min(y, height))
            x2 = max(0, min(x + w, width))
            y2 = max(0, min(y + h, height))

            bw = x2 - x1
            bh = y2 - y1

            if bw <= 0 or bh <= 0:
                continue

            xc = (x1 + x2) / 2 / width
            yc = (y1 + y2) / 2 / height
            nw = bw / width
            nh = bh / height

            label_lines.append(
                f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"
            )

        if not label_lines:
            stats["Skipped: invalid boxes"] += 1
            continue

        filename = f"person_{index:06d}"

        image_path = IMAGE_DIR / f"{filename}.jpg"
        label_path = LABEL_DIR / f"{filename}.txt"

        # Save image and annotation
        image.save(image_path, format="JPEG", quality=95)

        with open(label_path, "w", encoding="utf-8") as file:
            file.write("\n".join(label_lines))

        saved += 1
        stats["Saved images"] += 1
        stats["Saved person boxes"] += len(label_lines)

    except Exception as error:
        stats["Failed images"] += 1
        print(f"\nError on image {index}: {error}")

    # Stop after collecting the requested number
    if saved >= MAX_IMAGES:
        break

# ==========================================
# RESULTS
# ==========================================

print("\n===================================")
print("PERSON DATASET PREPARATION COMPLETE")
print("===================================")

print("Images scanned:", scanned)
print("Images saved:", saved)
print("Person boxes saved:", stats["Saved person boxes"])

print("\nStatistics:")
for key, value in stats.items():
    print(f"{key}: {value}")

print("\nOutput folders:")
print("Images:", IMAGE_DIR)
print("Labels:", LABEL_DIR)
