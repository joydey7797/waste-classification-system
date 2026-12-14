
from ultralytics import YOLO
import torch

OLD_MODEL = (
    "runs/detect/waste_detection/"
    "yolo11n_combined_finetune/weights/best.pt"
)

NEW_MODEL = (
    "runs/detect/runs/detect/waste_detection/"
    "yolo11n_background_finetune/weights/best.pt"
)

DATASETS = {
    "Original test": "dataset/yolo_trash/data.yaml",
    "Real-world test": "dataset/waste_detection/data.yaml"
}

DEVICE = 0 if torch.cuda.is_available() else "cpu"

MODELS = {
    "OLD": OLD_MODEL,
    "NEW": NEW_MODEL
}

for dataset_name, dataset_path in DATASETS.items():

    print("\n", "=" * 55)
    print("DATASET:", dataset_name)
    print("=" * 55)

    for model_name, model_path in MODELS.items():

        print("\nTesting:", model_name)

        model = YOLO(model_path)

        metrics = model.val(
            data=dataset_path,
            split="test",
            imgsz=320,
            batch=1,
            device=DEVICE,
            workers=0,
            plots=True
        )

        print("Precision:", round(metrics.box.mp, 4))
        print("Recall:", round(metrics.box.mr, 4))
        print("mAP50:", round(metrics.box.map50, 4))
        print("mAP50-95:", round(metrics.box.map, 4))
