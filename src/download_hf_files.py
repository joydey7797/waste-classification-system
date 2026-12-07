
from huggingface_hub import snapshot_download
from pathlib import Path
import shutil

REPO_ID = "manojgup/waste-segregation-dataset"

download_dir = Path("dataset/hf_download")
output_dir = Path("dataset/hf_raw")

print("Downloading Hugging Face repository...")

snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir=str(download_dir)
)

print("Repository download completed!")

# Find image files and organize by class folder
extensions = {".jpg", ".jpeg", ".png"}

counts = {"dry": 0, "wet": 0}

for image_path in download_dir.rglob("*"):

    if not image_path.is_file():
        continue

    if image_path.suffix.lower() not in extensions:
        continue

    # Identify class from folder names
    parts = [part.lower() for part in image_path.parts]

    class_name = None

    if "dry" in parts:
        class_name = "dry"
    elif "wet" in parts:
        class_name = "wet"

    if class_name is None:
        continue

    destination = output_dir / class_name
    destination.mkdir(parents=True, exist_ok=True)

    counts[class_name] += 1

    new_name = f"{class_name}_{counts[class_name]:05d}.jpg"

    shutil.copy2(image_path, destination / new_name)

print("\nImage organization completed!")
print("Dry images:", counts["dry"])
print("Wet images:", counts["wet"])
print("Total:", sum(counts.values()))
