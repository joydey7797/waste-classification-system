
from pathlib import Path
import torch
from ultralytics import YOLO


def main():

    DATA_YAML = "dataset/yolo_trash/data.yaml"

    EPOCHS = 50
    IMAGE_SIZE = 320
    BATCH_SIZE = 1

    DEVICE = 0 if torch.cuda.is_available() else "cpu"

    print("=" * 45)
    print("YOLO WASTE DETECTOR TRAINING")
    print("=" * 45)

    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    if not Path(DATA_YAML).exists():
        raise FileNotFoundError(DATA_YAML)

    print("\nLoading YOLO11n model...")
    model = YOLO("yolo11n.pt")

    print("Model loaded successfully!")

    print("\nStarting training...\n")

    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,

        # Important Windows memory fix
        workers=0,
        
       
        project="waste_detection",
        name="yolo11n_trash",
        exist_ok=True,

        pretrained=True,
        optimizer="auto",
        patience=12,

        save=True,
        plots=True,
        amp=True,
        cache=False,
        verbose=True
    )

    print("\nTraining completed!")

    best_model = (
        Path("runs/detect/waste_detection/yolo11n_trash/weights/best.pt")
    )

    print("Best model:", best_model)
    print("Model exists:", best_model.exists())


if __name__ == "__main__":
    main()
