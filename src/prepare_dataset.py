
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split
import cv2
import hashlib
import shutil

SOURCE = Path("dataset/hf_raw")
OUTPUT = Path("dataset/split")

CLASSES = ["dry", "wet"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}
RANDOM_STATE = 42

# Avoid accidentally mixing old and new split results
if OUTPUT.exists():
    raise SystemExit(
        f"{OUTPUT} already exists. Rename or remove it before running again."
    )

# Step 1: Read and validate images
records = []
hash_groups = defaultdict(list)

corrupted = 0

for class_name in CLASSES:
    folder = SOURCE / class_name

    if not folder.exists():
        raise SystemExit(f"Missing folder: {folder}")

    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        image = cv2.imread(str(path))

        if image is None:
            corrupted += 1
            print("Unreadable image:", path)
            continue

        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        record = {
            "path": path,
            "class": class_name,
            "hash": file_hash
        }

        hash_groups[file_hash].append(record)

# Step 2: Remove exact duplicates
duplicate_count = 0
ambiguous_count = 0

for group in hash_groups.values():
    labels = {item["class"] for item in group}

    if len(labels) > 1:
        # Same exact image assigned to different classes:
        # exclude all copies because the label is ambiguous.
        ambiguous_count += len(group)
        continue

    records.append(group[0])
    duplicate_count += len(group) - 1

print("\nImage checking completed!")
print("Corrupted images:", corrupted)
print("Exact duplicate copies removed:", duplicate_count)
print("Cross-class ambiguous images excluded:", ambiguous_count)

# Step 3: Prepare paths and labels
paths = [str(item["path"]) for item in records]
labels = [item["class"] for item in records]

for class_name in CLASSES:
    count = labels.count(class_name)
    print(f"{class_name}: {count} unique images")

if any(labels.count(c) < 3 for c in CLASSES):
    raise SystemExit("Not enough images in one or more classes.")

# Step 4: Split 70% training and 30% temporary
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    paths,
    labels,
    test_size=0.30,
    stratify=labels,
    random_state=RANDOM_STATE
)

# Step 5: Split temporary data equally into validation and testing
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    stratify=temp_labels,
    random_state=RANDOM_STATE
)

# Step 6: Copy images into output folders
def save_split(split_name, image_paths, image_labels):
    for class_name in CLASSES:
        (OUTPUT / split_name / class_name).mkdir(
            parents=True, exist_ok=True
        )

    counters = {class_name: 0 for class_name in CLASSES}

    for image_path, class_name in zip(image_paths, image_labels):
        source_path = Path(image_path)
        counters[class_name] += 1

        filename = (
            f"{class_name}_{counters[class_name]:05d}"
            f"{source_path.suffix.lower()}"
        )

        destination = OUTPUT / split_name / class_name / filename
        shutil.copy2(source_path, destination)

    print(f"{split_name}: {len(image_paths)} images")

save_split("train", train_paths, train_labels)
save_split("validation", val_paths, val_labels)
save_split("test", test_paths, test_labels)

print("\nDataset splitting completed successfully!")
print("Output folder:", OUTPUT)
