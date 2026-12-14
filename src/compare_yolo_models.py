
from ultralytics import YOLO
from pathlib import Path
import torch
import csv

MODELS = {
    "Original": "models/yolo11n_original_best.pt",
    "Fine-tuned": (
        "runs/detect/waste_detection/"
        "yolo11n_combined_finetune/weights/best.pt"
    ),
}

DATASETS = {
    "Original Test": "dataset/yolo_trash/data.yaml",
    "Real-world Test": "dataset/waste_detection/data.yaml",
}

def main():
    print("=" * 60)
    print("YOLO MODEL COMPARISON")
    print("=" * 60)

    print("CUDA:", torch.cuda.is_available())

    for dataset_name, yaml_path in DATASETS.items():
        print(f"\n{'=' * 50}")
        print("DATASET:", dataset_name)

        for model_name, model_path in MODELS.items():
            if not Path(model_path).exists():
                print("Missing model:", model_path)
                continue

            print(f"\nEvaluating {model_name}...")

            model = YOLO(model_path)

            metrics = model.val(
                data=yaml_path,
                split="test",
                imgsz=320,
                batch=1,
                device=0 if torch.cuda.is_available() else "cpu",
                workers=0,
                plots=True,
                verbose=False,
                project="results",
                name=f"{model_name.lower()}_{dataset_name.lower().replace(' ', '_')}",
                exist_ok=True
            )

            print("Precision:", round(metrics.box.mp, 4))
            print("Recall:", round(metrics.box.mr, 4))
            print("mAP50:", round(metrics.box.map50, 4))
            print("mAP50-95:", round(metrics.box.map, 4))

if __name__ == "__main__":
    main()
