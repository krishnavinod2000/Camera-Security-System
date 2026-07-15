from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_training_pipeline():
    """Train the detector using paths relative to this project."""
    model = YOLO(str(PROJECT_ROOT / "yolov8n.pt"))
    return model.train(
        data=str(PROJECT_ROOT / "data" / "data.yaml"),
        epochs=100,
        imgsz=640,
        batch=16,
        device="cpu",
        project=str(PROJECT_ROOT / "runs"),
        name="detector",
        cache=True,
    )


if __name__ == "__main__":
    run_training_pipeline()
