
from datasets import load_dataset
from pathlib import Path

# Hugging Face dataset ID
DATASET_ID = "manojgup/waste-segregation-dataset"

# Local destination
OUTPUT_DIR = Path("dataset/hf_raw")

print("Connecting to Hugging Face...")

# Download the training split
dataset = load_dataset(DATASET_ID, split="train")

# Read class names from dataset metadata
label_names = dataset.features["label"].names

print("\nAvailable classes:", label_names)
print("Total records:", len(dataset))

# Create folders for our two classes
for class_name in ["dry", "wet"]:
    (OUTPUT_DIR / class_name).mkdir(
        parents=True, exist_ok=True
    )

# Export dry and wet images
saved_counts = {"dry": 0, "wet": 0}

for index, item in enumerate(dataset):

    label_id = item["label"]
    class_name = label_names[label_id].lower()

    # Ignore e-waste and other classes
    if class_name not in ["dry", "wet"]:
        continue

    image = item["image"].convert("RGB")

    saved_counts[class_name] += 1

    filename = (
        OUTPUT_DIR
        / class_name
        / f"{class_name}_{index:05d}.jpg"
    )

    image.save(filename, "JPEG", quality=95)

    if (index + 1) % 500 == 0:
        print(f"Processed {index + 1} records...")

print("\nDownload and export completed!")

print("Dry images:", saved_counts["dry"])
print("Wet images:", saved_counts["wet"])
print("Total selected:", sum(saved_counts.values()))
