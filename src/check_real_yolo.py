from pathlib import Path

root = Path("dataset/waste_detection")
splits = ["train", "valid", "test"]

total_boxes = 0
total_empty = 0
errors = []

for split in splits:
    label_dir = root / "labels" / split
    box_count = 0
    empty_count = 0

    for file in label_dir.glob("*.txt"):
        lines = file.read_text().splitlines()

        if not lines:
            empty_count += 1
            continue

        for line_no, line in enumerate(lines, 1):
            parts = line.split()

            if len(parts) != 5:
                errors.append(f"{file.name}:{line_no} - expected 5 values")
                continue

            try:
                cls, x, y, w, h = map(float, parts)
            except ValueError:
                errors.append(f"{file.name}:{line_no} - non-numeric value")
                continue

            if cls != 0:
                errors.append(f"{file.name}:{line_no} - class ID is not 0")
                continue

            if not (0 <= x <= 1 and 0 <= y <= 1 and
                    0 < w <= 1 and 0 < h <= 1):
                errors.append(f"{file.name}:{line_no} - invalid normalized coordinates")
                continue

            if x - w / 2 < 0 or x + w / 2 > 1 or y - h / 2 < 0 or y + h / 2 > 1:
                errors.append(f"{file.name}:{line_no} - bounding box exceeds image")
                continue

            box_count += 1

    total_boxes += box_count
    total_empty += empty_count

    print(f"\n{split.upper()}")
    print("Valid bounding boxes:", box_count)
    print("Empty annotation files:", empty_count)

print("\n========== SUMMARY ==========")
print("Total valid boxes:", total_boxes)
print("Total empty files:", total_empty)
print("Total errors:", len(errors))

for error in errors[:30]:
    print("ERROR:", error)

if len(errors) > 30:
    print("...and", len(errors) - 30, "more errors")
