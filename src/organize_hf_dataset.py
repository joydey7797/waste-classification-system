
from pathlib import Path
import shutil

SOURCE = Path("dataset/hf_download")
DESTINATION = Path("dataset/hf_raw")

CLASSES = ["dry", "wet"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

counts = {name: 0 for name in CLASSES}

for image_path in SOURCE.rglob("*"):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in EXTENSIONS:
        continue

    # Find the class from any parent folder
    class_name = next(
        (part.lower() for part in image_path.parts
         if part.lower() in CLASSES),
        None
    )

    if class_name is None:
        continue

    destination_folder = DESTINATION / class_name
    destination_folder.mkdir(parents=True, exist_ok=True)

    counts[class_name] += 1

    new_name = f"{class_name}_{counts[class_name]:05d}{image_path.suffix.lower()}"

    shutil.copy2(
        image_path,
        destination_folder / new_name
    )

print("\nDataset organization completed!")
print("Dry images:", counts["dry"])
print("Wet images:", counts["wet"])
print("Total:", sum(counts.values()))
