
from datasets import load_dataset, DownloadConfig, config

# Increase streaming retry tolerance
config.STREAMING_READ_MAX_RETRIES = 30
config.STREAMING_READ_RETRY_INTERVAL = 5

print("Connecting to FineCoco...")

dataset = load_dataset(
    "finedet/coco2017",
    split="train",
    streaming=True,
    download_config=DownloadConfig(
        max_retries=10,
        resume_download=True
    )
)

person_images = 0
scanned = 0

for scanned, row in enumerate(dataset.take(100), start=1):

    categories = row["objects"]["category"]

    if 0 in categories:
        person_images += 1

        if person_images <= 5:
            print(
                f"Image {scanned}: "
                f"People={categories.count(0)}, "
                f"Categories={sorted(set(categories))}"
            )

print("\n========== RESULT ==========")
print("Images scanned:", scanned)
print("Images containing people:", person_images)
