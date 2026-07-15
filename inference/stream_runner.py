import json

import cv2
import numpy as np
from ultralytics import YOLO

from inference.rules import AdvancedSecurityRules


class SurveillanceStreamPipeline:
    def __init__(self, stream_source: str, config_path: str, model_path: str = "yolov8n.pt"):
        self.model = YOLO(model_path)
        self.source = stream_source

        with open(config_path, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)["cam_01"]

        self.zone = config["restricted_zones"][0]["polygon"]
        self.tripwire = config["tripwires"][0]["line"]
        self.engine = AdvancedSecurityRules(
            restricted_polygon=self.zone,
            tripwire_line=self.tripwire,
            loitering_limit=5.0,
        )

    def start_ingest(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open stream: {self.source}")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Do not force class 0: custom models need all configured classes.
                results = self.model.track(frame, persist=True, conf=0.40, verbose=False)
                if not results:
                    continue

                result = results[0]
                parsed_tracks = []
                if result.boxes is not None and result.boxes.id is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    ids = result.boxes.id.cpu().numpy().astype(int)
                    for bbox, track_id in zip(boxes, ids):
                        parsed_tracks.append({"track_id": track_id, "bbox": bbox.tolist()})

                for alert in self.engine.process_frame_tracks(parsed_tracks):
                    print(f"[ALERT] {alert['scenario']} (ID: {alert['track_id']}) -> {alert['msg']}")

                annotated_frame = result.plot()
                cv2.polylines(annotated_frame, [np.array(self.zone, np.int32)], True, (0, 0, 255), 2)
                cv2.line(annotated_frame, tuple(self.tripwire[0]), tuple(self.tripwire[1]), (255, 0, 0), 3)

                cv2.imshow("Security Stream Analytics Loop", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
