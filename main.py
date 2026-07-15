from pathlib import Path
from inference.stream_runner import SurveillanceStreamPipeline

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    weights_path = project_root / "best.pt"
    if not weights_path.exists():
        print(f"Weights not found at {weights_path}. Defaulting to pre-trained base model.")
        weights_path = project_root / "yolov8n.pt"

    # Swap with your live RTSP link ("rtsp://user:pass@IP:port/h264")
    video_source = project_root / "mp4.mp4"

    pipeline = SurveillanceStreamPipeline(
        stream_source=str(video_source),
        config_path=str(project_root / "data" / "zones" / "zones_config.json"),
        model_path=str(weights_path)
    )

    print("Initializing System Stream Execution Loop...")
    pipeline.start_ingest()
