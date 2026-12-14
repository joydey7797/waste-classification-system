
from pathlib import Path

import torch
from ultralytics import YOLO


# Configuration
MODEL_PATH = "models/yolo11n_original_best.pt"
DATA_YAML = "dataset/yolo_combined/data.yaml"

EPOCHS = 30
IMAGE_SIZE = 320
BATCH_SIZE = 1

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def main():
    print("=" * 45)
    print("YOLO11n REAL-WORLD FINE-TUNING")
    print("=" * 45)

    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(MODEL_PATH)

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(DATA_YAML)

    print("\nLoading original trained model...")
    model = YOLO(MODEL_PATH)

    print("Original model loaded successfully!")
    print("\nStarting fine-tuning...")

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=0,
        project="waste_detection",
        name="yolo11n_combined_finetune",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        patience=10,
        save=True,
        plots=True,
        amp=True,
        cache=False,
        verbose=True
    )

    print("\nFine-tuning completed!")

    best_model = Path(
        "runs/detect/waste_detection/"
        "yolo11n_combined_finetune/weights/best.pt"
    )

    print("Best model:", best_model)
    print("Model exists:", best_model.exists())


if __name__ == "__main__":
    main()
