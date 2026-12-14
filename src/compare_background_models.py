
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

DATASET = "dataset/yolo_combined/data.yaml"

DEVICE = 0 if torch.cuda.is_available() else "cpu"

models_to_test = {
    "OLD MODEL": OLD_MODEL,
    "NEW MODEL": NEW_MODEL
}

for name, path in models_to_test.items():

    print("\n" + "=" * 55)
    print("EVALUATING:", name)
    print("=" * 55)

    model = YOLO(path)

    metrics = model.val(
        data=DATASET,
        split="val",
        imgsz=320,
        batch=1,
        device=DEVICE,
        workers=0,
        plots=True
    )

    print("\nRESULTS:", name)
    print("Precision:", round(metrics.box.mp, 4))
    print("Recall:", round(metrics.box.mr, 4))
    print("mAP50:", round(metrics.box.map50, 4))
    print("mAP50-95:", round(metrics.box.map, 4))
