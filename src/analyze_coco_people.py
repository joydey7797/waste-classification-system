
from datasets import load_dataset
from collections import Counter

print("Loading COCO training stream...")

ds = load_dataset(
    "finedet/coco2017",
    split="train",
    streaming=True
)

buckets = Counter()
object_counts = Counter()

for i, row in enumerate(ds.take(1000), start=1):

    categories = row["objects"]["category"]

    people = categories.count(0)

    if people == 0:
        buckets["No person"] += 1
    elif people <= 5:
        buckets["1-5 people"] += 1
    elif people <= 10:
        buckets["6-10 people"] += 1
    else:
        buckets["More than 10 people"] += 1

    if 1 <= people <= 5:
        object_counts.update(categories)

print("\n========== RESULTS ==========")
print("Images scanned:", i)
print("Person distribution:", dict(buckets))

print("\nMost common objects in selected images:")

for category, count in object_counts.most_common(15):
    print(category, count)
