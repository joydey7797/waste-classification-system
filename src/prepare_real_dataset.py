
import cv2
import hashlib
import shutil
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split

SOURCE = Path("dataset/real_world/cleaned")
DEST = Path("dataset/real_world/split")

CLASSES = ["dry", "wet"]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# Stop rather than accidentally overwrite an existing split
if DEST.exists():
    raise FileExistsError(
        f"{DEST} already exists. Rename or remove it before running again."
    )

# 1. Find readable images and calculate exact hashes
records = []
hash_classes = defaultdict(set)

for category in CLASSES:
    folder = SOURCE / category

    if not folder.exists():
        raise FileNotFoundError(f"Missing folder: {folder}")

    for path in folder.iterdir():
        if path.suffix.lower() not in VALID_EXTENSIONS:
            continue

        image = cv2.imread(str(path))

        if image is None:
            print("Unreadable image:", path)
            continue

        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        records.append((path, category, digest))
        hash_classes[digest].add(category)

# 2. Exclude exact duplicates appearing across different classes
cross_class_hashes = {
    digest for digest, labels in hash_classes.items()
    if len(labels) > 1
}

if cross_class_hashes:
    print("\nWARNING: Identical images found in different classes.")
    print("These images will be excluded for manual inspection.")

# 3. Remove exact duplicates within each class
seen = set()
unique_records = []

for path, category, digest in records:
    if digest in cross_class_hashes:
        continue

    key = (category, digest)

    if key in seen:
        print("Duplicate skipped:", path.name)
        continue

    seen.add(key)
    unique_records.append((path, category))

print("\nUnique image counts:")

# 4. Split each class separately
for category in CLASSES:
    files = [
        path for path, label in unique_records
        if label == category
    ]

    n = len(files)
    n_test = max(1, round(n * 0.15))
    n_val = max(1, round(n * 0.15))

    if n - n_test - n_val < 1:
        raise ValueError(f"Not enough images in {category}")

    train_val, test = train_test_split(
        files,
        test_size=n_test,
        random_state=42
    )

    train, val = train_test_split(
        train_val,
        test_size=n_val,
        random_state=42
    )

    splits = {
        "train": train,
        "validation": val,
        "test": test
    }

    for split_name, paths in splits.items():
        output_dir = DEST / split_name / category
        output_dir.mkdir(parents=True, exist_ok=True)

        for path in paths:
            shutil.copy2(path, output_dir / path.name)

    print(
        f"{category.upper()}: "
        f"Train={len(train)}, "
        f"Validation={len(val)}, "
        f"Test={len(test)}"
    )

print("\nDataset preparation completed!")
print("Output:", DEST)
