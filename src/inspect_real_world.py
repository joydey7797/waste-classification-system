from ultralytics import YOLO

MODEL = (
    "runs/detect/waste_detection/"
    "yolo11n_combined_finetune/weights/best.pt"
)

SOURCE = "dataset/waste_detection/images/test"

def main():
    print("Loading fine-tuned YOLO model...")

    model = YOLO(MODEL)

    print("Running predictions on real-world test images...")

    model.predict(
        source=SOURCE,
        imgsz=320,
        conf=0.25,
        iou=0.45,
        device=0,
        save=True,
        save_txt=True,
        save_conf=True,
        project="results",
        name="real_world_predictions",
        exist_ok=True
    )

    print("\nPrediction inspection completed!")
    print("Check: runs/detect/results/real_world_predictions")

if __name__ == "__main__":
    main()